/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "catch.hpp"

#include "../test_utils.hpp"
#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/datastruct/projection/BinIterator.hpp"
#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include "yrt-pet/datastruct/projection/ListModeLUT.hpp"
#include "yrt-pet/datastruct/projection/Rebinning.hpp"
#include "yrt-pet/datastruct/projection/SparseHistogram.hpp"
#include "yrt-pet/datastruct/projection/UniformHistogram.hpp"
#include "yrt-pet/datastruct/scanner/DetCoord.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"
#include "yrt-pet/utils/Tools.hpp"

#include <ctime>
#include <filesystem>
#include <numeric>
#include <random>

namespace
{
double sumHistogram(const yrt::Histogram3D& histo)
{
	const float* ptr = histo.getData().getRawPointer();
	return std::accumulate(ptr, ptr + histo.count(), 0.0);
}

void fillRandom(yrt::Histogram3D& histo, std::default_random_engine& engine)
{
	std::uniform_real_distribution<float> dist(0.0f, 10.0f);
	float* ptr = histo.getData().getRawPointer();
	for (size_t i = 0; i < histo.count(); i++)
	{
		ptr[i] = dist(engine);
	}
}

// Fake scanner with a gap between its two halves (like gaps between blocks)
std::unique_ptr<yrt::Scanner> makeGapScanner(float gap)
{
	auto scanner = yrt::util::test::makeFakeScanner();
	const size_t numRings = scanner->numRings;
	const size_t detsPerRing = scanner->detsPerRing;
	auto detCoord = std::make_shared<yrt::DetCoordOwned>();
	detCoord->allocate(scanner->getNumDets());
	for (yrt::det_id_t d = 0; d < scanner->getNumDets(); d++)
	{
		const auto pos = scanner->getDetectorPos(d);
		const auto orient = scanner->getDetectorOrient(d);
		const size_t ring = (d / detsPerRing) % numRings;
		detCoord->setXpos(d, pos.x);
		detCoord->setYpos(d, pos.y);
		detCoord->setZpos(d, pos.z + (ring >= numRings / 2 ? gap : 0.0f));
		detCoord->setXorient(d, orient.x);
		detCoord->setYorient(d, orient.y);
		detCoord->setZorient(d, orient.z);
	}
	scanner->setDetectorSetup(detCoord);
	return scanner;
}
}  // namespace

TEST_CASE("rebinning-scanner", "[rebin]")
{
	auto scanner = yrt::util::test::makeFakeScanner();
	auto scanner2D = yrt::SSRB::createRebinnedScanner(*scanner);

	const size_t numRings = scanner->numRings;
	const size_t detsPerRing = scanner->detsPerRing;

	REQUIRE(scanner2D->numRings == 2 * numRings - 1);
	REQUIRE(scanner2D->maxRingDiff == 0);
	REQUIRE(scanner2D->detsPerRing == detsPerRing);
	REQUIRE(scanner2D->numDOI == scanner->numDOI);
	REQUIRE(scanner2D->getNumDets() == scanner2D->getExpectedNumDets());

	SECTION("plane-positions")
	{
		for (size_t doi = 0; doi < scanner->numDOI; doi++)
		{
			for (size_t plane = 0; plane < scanner2D->numRings; plane++)
			{
				const size_t r1 = plane / 2;
				const size_t r2 = (plane + 1) / 2;
				for (size_t c = 0; c < detsPerRing; c += 7)
				{
					const auto p1 = scanner->getDetectorPos(
					    c + (r1 + doi * numRings) * detsPerRing);
					const auto p2 = scanner->getDetectorPos(
					    c + (r2 + doi * numRings) * detsPerRing);
					const auto pv = scanner2D->getDetectorPos(
					    c + (plane + doi * scanner2D->numRings) * detsPerRing);
					CHECK(pv.x == Approx(p1.x));
					CHECK(pv.y == Approx(p1.y));
					CHECK(pv.z == Approx(0.5f * (p1.z + p2.z)).margin(1e-3));
				}
			}
		}
	}

	SECTION("write-read")
	{
		const auto tmpDir = std::filesystem::temp_directory_path();
		const std::string fname = (tmpDir / "yrt_rebin_scanner.json").string();
		yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
		ssrb.writeRebinnedScanner(fname);

		yrt::Scanner scannerRead{fname};
		REQUIRE(scannerRead.numRings == scanner2D->numRings);
		REQUIRE(scannerRead.maxRingDiff == 0);
		REQUIRE(scannerRead.detsPerRing == detsPerRing);
		REQUIRE(scannerRead.minAngDiff == scanner->minAngDiff);
		REQUIRE(scannerRead.crystalSize_z == Approx(scanner->crystalSize_z));
		for (yrt::det_id_t d = 0; d < scannerRead.getNumDets(); d += 13)
		{
			const auto p = scannerRead.getDetectorPos(d);
			const auto pRef = scanner2D->getDetectorPos(d);
			CHECK(p.x == Approx(pRef.x));
			CHECK(p.y == Approx(pRef.y));
			CHECK(p.z == Approx(pRef.z));
		}

		// Same parameters: no error
		yrt::SSRB ssrbRead{*scanner, scannerRead, yrt::RebinParams{}};
		REQUIRE_NOTHROW(ssrbRead.checkRebinnedScannerFile(fname));

		// Different maximum ring difference: error
		yrt::RebinParams paramsOther;
		paramsOther.maxRingDiff = 2;
		yrt::SSRB ssrbOther{*scanner, scannerRead, paramsOther};
		REQUIRE_THROWS(ssrbOther.checkRebinnedScannerFile(fname));

		std::filesystem::remove(fname);
		std::filesystem::remove(yrt::util::replaceExtension(fname, "lut"));
	}
}

TEST_CASE("rebinning-mapping", "[rebin]")
{
	auto scanner = yrt::util::test::makeFakeScanner();
	yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
	const yrt::Histogram3DAlias histo3D{*scanner};

	std::default_random_engine engine(
	    static_cast<unsigned int>(std::time(nullptr)));
	std::uniform_int_distribution<yrt::bin_t> binDist(0, histo3D.count() - 1);

	for (int i = 0; i < 1000; i++)
	{
		const auto [d1, d2] = histo3D.getDetPairFromBinId(binDist(engine));
		yrt::coord_t c1, r1, doi1, c2, r2, doi2;
		ssrb.getDetectorCoords(d1, c1, r1, doi1);
		ssrb.getDetectorCoords(d2, c2, r2, doi2);
		REQUIRE(d1 ==
		        c1 + (r1 + doi1 * scanner->numRings) * scanner->detsPerRing);

		const yrt::coord_t plane = ssrb.getPlane(d1, d2);
		REQUIRE(plane == r1 + r2);

		const auto [dv1, dv2] = ssrb.getRebinnedDetPair(d1, d2, plane);
		yrt::coord_t cv1, pv1, doiv1, cv2, pv2, doiv2;
		const auto& scanner2D = ssrb.getScanner2D();
		const size_t detsPerDOI2D = scanner2D.numRings * scanner2D.detsPerRing;
		doiv1 = dv1 / detsPerDOI2D;
		pv1 = (dv1 % detsPerDOI2D) / scanner2D.detsPerRing;
		cv1 = dv1 % scanner2D.detsPerRing;
		doiv2 = dv2 / detsPerDOI2D;
		pv2 = (dv2 % detsPerDOI2D) / scanner2D.detsPerRing;
		cv2 = dv2 % scanner2D.detsPerRing;
		REQUIRE(cv1 == c1);
		REQUIRE(cv2 == c2);
		REQUIRE(doiv1 == doi1);
		REQUIRE(doiv2 == doi2);
		REQUIRE(pv1 == plane);
		REQUIRE(pv2 == plane);

		// The rebinned LOR is transaxially identical
		const auto p1 = scanner->getDetectorPos(d1);
		const auto pv1Pos = scanner2D.getDetectorPos(dv1);
		REQUIRE(pv1Pos.x == Approx(p1.x));
		REQUIRE(pv1Pos.y == Approx(p1.y));

		// Path length factor is 1/cos(theta)
		const auto p2 = scanner->getDetectorPos(d2);
		const float dz = p2.z - p1.z;
		const float lTrans = std::hypot(p2.x - p1.x, p2.y - p1.y);
		REQUIRE(ssrb.getPathLengthFactor(d1, d2) ==
		        Approx(std::sqrt(lTrans * lTrans + dz * dz) / lTrans));
	}
}

TEST_CASE("rebinning-gaps", "[rebin]")
{
	// Scanner with a gap between the two halves (like gaps between blocks)
	auto scanner = makeGapScanner(20.0f);
	const size_t numRings = scanner->numRings;
	const size_t detsPerRing = scanner->detsPerRing;

	// Planes on the rings and halfway between them
	yrt::RebinParams params;
	params.evenPlanes = false;
	yrt::SSRB ssrb{*scanner, params};
	size_t numMoved = 0;
	for (size_t r1 = 0; r1 < numRings; r1++)
	{
		for (size_t r2 = 0; r2 < numRings; r2++)
		{
			const yrt::det_id_t d1 = r1 * detsPerRing;
			const yrt::det_id_t d2 = detsPerRing / 2 + r2 * detsPerRing;
			const float zMid = 0.5f * (scanner->getDetectorPos(d1).z +
			                           scanner->getDetectorPos(d2).z);
			const yrt::coord_t plane = ssrb.getPlane(d1, d2);
			// No other plane is closer to the middle of the LOR
			for (yrt::coord_t p = 0; p < ssrb.getNumPlanes(); p++)
			{
				REQUIRE(std::abs(ssrb.getPlaneZ(plane) - zMid) <=
				        std::abs(ssrb.getPlaneZ(p) - zMid) + 1e-4f);
			}
			if (plane != r1 + r2)
			{
				numMoved++;
			}
		}
	}
	REQUIRE(numMoved > 0);
}

TEST_CASE("rebinning-even-planes", "[rebin]")
{
	auto scanner = makeGapScanner(20.0f);
	const size_t numRings = scanner->numRings;
	const size_t detsPerRing = scanner->detsPerRing;
	yrt::RebinParams params;
	params.evenPlanes = true;
	yrt::SSRB ssrb{*scanner, params};
	const size_t numPlanes = ssrb.getNumPlanes();

	// Evenly spaced between the first and the last rings
	const float zFirst = scanner->getDetectorPos(0).z;
	const float zLast = scanner->getDetectorPos((numRings - 1) * detsPerRing).z;
	for (size_t plane = 0; plane < numPlanes; plane++)
	{
		REQUIRE(ssrb.getPlaneZ(plane) ==
		        Approx(zFirst + (zLast - zFirst) * plane / (numPlanes - 1)));
	}

	const float spacing = (zLast - zFirst) / (numPlanes - 1);

	// Plane closest to the middle of the LOR
	for (size_t r1 = 0; r1 < numRings; r1++)
	{
		for (size_t r2 = 0; r2 < numRings; r2++)
		{
			const yrt::det_id_t d1 = r1 * detsPerRing;
			const yrt::det_id_t d2 = detsPerRing / 2 + r2 * detsPerRing;
			const float zMid = 0.5f * (scanner->getDetectorPos(d1).z +
			                           scanner->getDetectorPos(d2).z);
			const yrt::coord_t plane = ssrb.getPlane(d1, d2);
			for (yrt::coord_t p = 0; p < numPlanes; p++)
			{
				REQUIRE(std::abs(ssrb.getPlaneZ(plane) - zMid) <=
				        std::abs(ssrb.getPlaneZ(p) - zMid) + 1e-4f);
			}
			// At most half a plane away
			REQUIRE(std::abs(ssrb.getPlaneZ(plane) - zMid) <=
			        0.5f * spacing + 1e-4f);
		}
	}

	// The option is recorded in the scanner file
	const auto tmpDir = std::filesystem::temp_directory_path();
	const std::string fname = (tmpDir / "yrt_rebin_even.json").string();
	ssrb.writeRebinnedScanner(fname);
	yrt::Scanner scannerRead{fname};
	yrt::SSRB ssrbRead{*scanner, scannerRead, params};
	REQUIRE_NOTHROW(ssrbRead.checkRebinnedScannerFile(fname));
	yrt::RebinParams paramsRing;
	paramsRing.evenPlanes = false;
	yrt::SSRB ssrbOther{*scanner, scannerRead, paramsRing};
	REQUIRE_THROWS(ssrbOther.checkRebinnedScannerFile(fname));
	std::filesystem::remove(fname);

	// Image with one slice per plane
	const yrt::ImageParams transParams{64,    48,   10,    120.0f, 90.0f,
	                                   50.0f, 1.0f, -2.0f, 0.0f};
	const yrt::ImageParams imgParams = ssrb.getImageParams(transParams);
	REQUIRE(imgParams.nx == 64);
	REQUIRE(imgParams.ny == 48);
	REQUIRE(imgParams.length_x == Approx(120.0f));
	REQUIRE(imgParams.off_y == Approx(-2.0f));
	REQUIRE(imgParams.nz == static_cast<yrt::ssize_t>(numPlanes));
	REQUIRE(imgParams.vz == Approx(spacing));
	for (size_t plane = 0; plane < numPlanes; plane++)
	{
		const float zSlice = -0.5f * imgParams.length_z + imgParams.off_z +
		                     (plane + 0.5f) * imgParams.vz;
		REQUIRE(zSlice == Approx(ssrb.getPlaneZ(plane)).margin(1e-3));
	}
	// Planes not evenly spaced: no regular grid
	yrt::SSRB ssrbRing{*scanner, paramsRing};
	REQUIRE_THROWS(ssrbRing.getImageParams(transParams));
	std::filesystem::remove(yrt::util::replaceExtension(fname, "lut"));
}

TEST_CASE("rebinning-data", "[rebin]")
{
	auto scanner = yrt::util::test::makeFakeScanner();
	std::default_random_engine engine(
	    static_cast<unsigned int>(std::time(nullptr)));

	auto histo3D = std::make_unique<yrt::Histogram3DOwned>(*scanner);
	histo3D->allocate();
	fillRandom(*histo3D, engine);

	SECTION("count-conservation")
	{
		yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
		yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
		histo2D.allocate();
		histo2D.clearProjections(0.0f);
		ssrb.rebinData(*histo3D, histo2D);
		REQUIRE(sumHistogram(histo2D) ==
		        Approx(sumHistogram(*histo3D)).epsilon(1e-5));
	}

	SECTION("max-ring-diff")
	{
		yrt::RebinParams params;
		params.maxRingDiff = 2;
		yrt::SSRB ssrb{*scanner, params};
		yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
		histo2D.allocate();
		histo2D.clearProjections(0.0f);
		ssrb.rebinData(*histo3D, histo2D);

		double sumExpected = 0.0;
		for (yrt::bin_t bin = 0; bin < histo3D->count(); bin++)
		{
			const auto [d1, d2] = histo3D->getDetPairFromBinId(bin);
			yrt::coord_t c1, r1, doi1, c2, r2, doi2;
			ssrb.getDetectorCoords(d1, c1, r1, doi1);
			ssrb.getDetectorCoords(d2, c2, r2, doi2);
			if (std::abs(static_cast<int>(r1) - static_cast<int>(r2)) <= 2)
			{
				sumExpected += histo3D->getProjectionValue(bin);
			}
		}
		REQUIRE(sumHistogram(histo2D) == Approx(sumExpected).epsilon(1e-5));
	}

	SECTION("single-bin")
	{
		// Every bin of the 3D histogram lands in the expected 2.5D bin
		yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
		yrt::Histogram3DOwned histoSingle{*scanner};
		histoSingle.allocate();
		yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
		histo2D.allocate();

		std::uniform_int_distribution<yrt::bin_t> binDist(0,
		                                                  histo3D->count() - 1);
		for (int i = 0; i < 20; i++)
		{
			const yrt::bin_t bin = binDist(engine);
			histoSingle.clearProjections(0.0f);
			histoSingle.setProjectionValue(bin, 3.0f);
			histo2D.clearProjections(0.0f);
			ssrb.rebinData(histoSingle, histo2D);

			const auto [d1, d2] = histoSingle.getDetPairFromBinId(bin);
			const auto [dv1, dv2] =
			    ssrb.getRebinnedDetPair(d1, d2, ssrb.getPlane(d1, d2));
			const yrt::bin_t binOut = histo2D.getBinIdFromDetPair(dv1, dv2);
			REQUIRE(histo2D.getProjectionValue(binOut) == 3.0f);
			REQUIRE(sumHistogram(histo2D) == Approx(3.0));
		}
	}

	SECTION("listmode-histogram")
	{
		// Rebinning a list-mode or its histogram gives the same result
		const size_t numEvents = 5000;
		yrt::ListModeLUTOwned lm{*scanner};
		lm.allocate(numEvents);
		std::uniform_int_distribution<yrt::bin_t> binDist(0,
		                                                  histo3D->count() - 1);
		for (size_t i = 0; i < numEvents; i++)
		{
			const auto [d1, d2] = histo3D->getDetPairFromBinId(binDist(engine));
			lm.setDetectorIdsOfEvent(i, d1, d2);
			lm.setTimestampOfEvent(i, 0);
		}
		auto histoLM = yrt::util::convertToHistogram3D<true, false>(lm);

		yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
		yrt::Histogram3DOwned histo2D_lm{ssrb.getScanner2D()};
		histo2D_lm.allocate();
		histo2D_lm.clearProjections(0.0f);
		ssrb.rebinData(lm, histo2D_lm);
		yrt::Histogram3DOwned histo2D_his{ssrb.getScanner2D()};
		histo2D_his.allocate();
		histo2D_his.clearProjections(0.0f);
		ssrb.rebinData(*histoLM, histo2D_his);

		REQUIRE(sumHistogram(histo2D_lm) == Approx(numEvents));
		REQUIRE(yrt::util::test::allclose(histo2D_lm.getData().getRawPointer(),
		                                  histo2D_his.getData().getRawPointer(),
		                                  histo2D_lm.count()));
	}
}

TEST_CASE("rebinning-sensitivity", "[rebin]")
{
	auto scanner = yrt::util::test::makeFakeScanner();
	yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
	const yrt::Histogram3DAlias histo3D{*scanner};

	// Expected value: sum of 1/cos(theta) over the LORs of each 2.5D bin
	yrt::Histogram3DOwned histoRef{ssrb.getScanner2D()};
	histoRef.allocate();
	histoRef.clearProjections(0.0f);
	for (yrt::bin_t bin = 0; bin < histo3D.count(); bin++)
	{
		const auto [d1, d2] = histo3D.getDetPairFromBinId(bin);
		const auto [dv1, dv2] =
		    ssrb.getRebinnedDetPair(d1, d2, ssrb.getPlane(d1, d2));
		histoRef.incrementProjection(histoRef.getBinIdFromDetPair(dv1, dv2),
		                             ssrb.getPathLengthFactor(d1, d2));
	}

	SECTION("geometric")
	{
		yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
		histo2D.allocate();
		histo2D.clearProjections(0.0f);
		ssrb.rebinSensitivity(histo2D);
		REQUIRE(yrt::util::test::allclose(histoRef.getData().getRawPointer(),
		                                  histo2D.getData().getRawPointer(),
		                                  histo2D.count(), 1e-4f));
	}

	SECTION("sensitivity-acf")
	{
		// Uniform sensitivity of 4 (inverted) and ACF of 0.5: factor 0.125
		yrt::UniformHistogram sens{*scanner, 4.0f};
		yrt::UniformHistogram acf{*scanner, 0.5f};
		yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
		histo2D.allocate();
		histo2D.clearProjections(0.0f);
		ssrb.rebinSensitivity(histo2D, &sens, true, &acf);
		REQUIRE(sumHistogram(histo2D) ==
		        Approx(0.125 * sumHistogram(histoRef)).epsilon(1e-4));
	}

	SECTION("product-before-sum")
	{
		// Random sensitivity and ACF: the product is taken per LOR
		std::default_random_engine engine(
		    static_cast<unsigned int>(std::time(nullptr)));
		yrt::Histogram3DOwned sens{*scanner};
		sens.allocate();
		fillRandom(sens, engine);
		yrt::Histogram3DOwned acf{*scanner};
		acf.allocate();
		fillRandom(acf, engine);

		double sumExpected = 0.0;
		for (yrt::bin_t bin = 0; bin < histo3D.count(); bin++)
		{
			const auto [d1, d2] = histo3D.getDetPairFromBinId(bin);
			sumExpected += static_cast<double>(sens.getProjectionValue(bin)) *
			               acf.getProjectionValue(bin) *
			               ssrb.getPathLengthFactor(d1, d2);
		}
		yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
		histo2D.allocate();
		histo2D.clearProjections(0.0f);
		ssrb.rebinSensitivity(histo2D, &sens, false, &acf);
		REQUIRE(sumHistogram(histo2D) == Approx(sumExpected).epsilon(1e-4));
	}

	SECTION("attenuation-precomputed")
	{
		// The ACF from one Siddon projection per LOR and from a forward
		// projection of all the LORs beforehand agree
		const yrt::ImageParams imgParams{32, 32, 16, 160.0f, 160.0f, 160.0f};
		yrt::ImageOwned att{imgParams};
		att.allocate();
		std::default_random_engine engine(
		    static_cast<unsigned int>(std::time(nullptr)));
		std::uniform_real_distribution<float> dist(0.0f, 0.2f);
		float* att_ptr = att.getRawPointer();
		for (size_t i = 0; i < 32 * 32 * 16; i++)
		{
			att_ptr[i] = dist(engine);
		}
		yrt::UniformHistogram sens{*scanner, 2.0f};
		yrt::Histogram3DOwned histoPerLOR{ssrb.getScanner2D()};
		histoPerLOR.allocate();
		histoPerLOR.clearProjections(0.0f);
		ssrb.rebinSensitivity(histoPerLOR, &sens, true, nullptr, &att);
		yrt::Histogram3DOwned histoPre{ssrb.getScanner2D()};
		histoPre.allocate();
		histoPre.clearProjections(0.0f);
		ssrb.rebinSensitivity(histoPre, &sens, true, nullptr, &att, nullptr,
		                      true);
		REQUIRE(sumHistogram(histoPre) < 0.5 * sumHistogram(histoRef));
		REQUIRE(yrt::util::test::allclose(histoPerLOR.getData().getRawPointer(),
		                                  histoPre.getData().getRawPointer(),
		                                  histoPre.count(), 1e-3f));
	}

	SECTION("partial-sensitivity")
	{
		// Sensitivity histogram covering only some detector pairs (like the GE
		// histograms): only its LORs contribute
		std::default_random_engine engine(
		    static_cast<unsigned int>(std::time(nullptr)));
		std::uniform_real_distribution<float> dist(0.5f, 2.0f);
		yrt::SparseHistogram sens{*scanner};
		yrt::Histogram3DOwned sensFull{*scanner};
		sensFull.allocate();
		sensFull.clearProjections(0.0f);
		for (yrt::bin_t bin = 0; bin < histo3D.count(); bin += 3)
		{
			const float value = dist(engine);
			sens.accumulate(histo3D.getDetPairFromBinId(bin), value);
			sensFull.setProjectionValue(bin, value);
		}
		yrt::UniformHistogram acf{*scanner, 0.5f};
		yrt::Histogram3DOwned histoSparse{ssrb.getScanner2D()};
		histoSparse.allocate();
		histoSparse.clearProjections(0.0f);
		ssrb.rebinSensitivity(histoSparse, &sens, false, &acf);
		yrt::Histogram3DOwned histoFull{ssrb.getScanner2D()};
		histoFull.allocate();
		histoFull.clearProjections(0.0f);
		ssrb.rebinSensitivity(histoFull, &sensFull, false, &acf);
		REQUIRE(yrt::util::test::allclose(histoFull.getData().getRawPointer(),
		                                  histoSparse.getData().getRawPointer(),
		                                  histoFull.count(), 1e-4f));
		REQUIRE(sumHistogram(histoSparse) > 0.0);
	}
}

// Histogram without bins giving s(d1) * s(d2) for any detector pair, like
// randoms estimated from singles rates
class ProductHistogram : public yrt::Histogram
{
public:
	ProductHistogram(const yrt::Scanner& scanner, std::vector<float> singles)
	    : yrt::Histogram(scanner), m_singles(std::move(singles))
	{
	}
	float getProjectionValueFromHistogramBin(
	    yrt::histo_bin_t histoBinId) const override
	{
		const auto [d1, d2] = std::get<yrt::det_pair_t>(histoBinId);
		return m_singles[d1] * m_singles[d2];
	}
	size_t count() const override { return 0; }
	float getProjectionValue(yrt::bin_t) const override { return 0.0f; }
	void setProjectionValue(yrt::bin_t, float) override {}
	yrt::det_id_t getDetector1(yrt::bin_t) const override { return 0; }
	yrt::det_id_t getDetector2(yrt::bin_t) const override { return 0; }
	std::unique_ptr<yrt::BinIterator> getBinIter(int, int) const override
	{
		return nullptr;
	}

private:
	std::vector<float> m_singles;
};

TEST_CASE("rebinning-additive-all-lors", "[rebin]")
{
	// A histogram without bins is rebinned over all the LORs of the 3D
	// scanner, like a Histogram3D holding the same values
	auto scanner = yrt::util::test::makeFakeScanner();
	yrt::SSRB ssrb{*scanner, yrt::RebinParams{4}};
	const yrt::Histogram3DAlias histo3D{*scanner};

	std::default_random_engine engine(
	    static_cast<unsigned int>(std::time(nullptr)));
	std::uniform_real_distribution<float> dist(0.5f, 2.0f);
	std::vector<float> singles(scanner->getNumDets());
	for (auto& s : singles)
	{
		s = dist(engine);
	}
	const ProductHistogram randomsHis{*scanner, singles};

	yrt::Histogram3DOwned randoms3D{*scanner};
	randoms3D.allocate();
	for (yrt::bin_t bin = 0; bin < histo3D.count(); bin++)
	{
		const auto [d1, d2] = histo3D.getDetPairFromBinId(bin);
		randoms3D.setProjectionValue(bin, singles[d1] * singles[d2]);
	}

	yrt::Histogram3DOwned histoRef{ssrb.getScanner2D()};
	histoRef.allocate();
	histoRef.clearProjections(0.0f);
	ssrb.rebinAdditive(randoms3D, histoRef);

	yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
	histo2D.allocate();
	histo2D.clearProjections(0.0f);
	ssrb.rebinAdditive(randomsHis, histo2D);

	REQUIRE(sumHistogram(histo2D) > 0.0);
	REQUIRE(yrt::util::test::allclose(histoRef.getData().getRawPointer(),
	                                  histo2D.getData().getRawPointer(),
	                                  histo2D.count(), 1e-4f));
}

TEST_CASE("rebinning-min-angle", "[rebin]")
{
	// Detector pairs below the minimum angle difference of the scanner are
	// not in the 2.5D histogram: they are skipped, not an error
	auto scanner = yrt::util::test::makeFakeScanner();
	REQUIRE(scanner->minAngDiff > 2);
	yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
	const size_t n = scanner->detsPerRing;

	const yrt::det_id_t d1 = 3 + n;
	const yrt::det_id_t d2Close = 5 + 2 * n;        // 2 crystals apart
	const yrt::det_id_t d2Far = 3 + n / 2 + 2 * n;  // opposite
	REQUIRE_FALSE(ssrb.isPairAccepted(d1, d2Close));
	REQUIRE(ssrb.isPairAccepted(d1, d2Far));

	yrt::ListModeLUTOwned lm{*scanner};
	lm.allocate(3);
	lm.setDetectorIdsOfEvent(0, d1, d2Close);
	lm.setDetectorIdsOfEvent(1, d1, d2Far);
	lm.setDetectorIdsOfEvent(2, d2Close, d1);
	yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
	histo2D.allocate();
	histo2D.clearProjections(0.0f);
	REQUIRE_NOTHROW(ssrb.rebinData(lm, histo2D));
	REQUIRE(sumHistogram(histo2D) == Approx(1.0));

	// Same for a sensitivity histogram holding such a pair
	yrt::SparseHistogram sens{*scanner};
	sens.accumulate(yrt::det_pair_t{d1, d2Close}, 1.0f);
	sens.accumulate(yrt::det_pair_t{d1, d2Far}, 1.0f);
	histo2D.clearProjections(0.0f);
	REQUIRE_NOTHROW(ssrb.rebinSensitivity(histo2D, &sens));
	REQUIRE(sumHistogram(histo2D) ==
	        Approx(ssrb.getPathLengthFactor(d1, d2Far)));
}

TEST_CASE("rebinning-tof-ignored", "[rebin]")
{
	// The TOF values of a list-mode do not change the rebinning
	auto scanner = yrt::util::test::makeFakeScanner();
	yrt::SSRB ssrb{*scanner, yrt::RebinParams{}};
	const yrt::Histogram3DAlias histo3D{*scanner};

	std::default_random_engine engine(
	    static_cast<unsigned int>(std::time(nullptr)));
	std::uniform_int_distribution<yrt::bin_t> binDist(0, histo3D.count() - 1);
	std::uniform_real_distribution<float> tofDist(-800.0f, 800.0f);
	const size_t numEvents = 2000;
	yrt::ListModeLUTOwned lm{*scanner, false};
	yrt::ListModeLUTOwned lmTOF{*scanner, true};
	lm.allocate(numEvents);
	lmTOF.allocate(numEvents);
	for (size_t i = 0; i < numEvents; i++)
	{
		const auto [d1, d2] = histo3D.getDetPairFromBinId(binDist(engine));
		lm.setDetectorIdsOfEvent(i, d1, d2);
		lm.setTimestampOfEvent(i, 0);
		lmTOF.setDetectorIdsOfEvent(i, d1, d2);
		lmTOF.setTimestampOfEvent(i, 0);
		lmTOF.setTOFValueOfEvent(i, tofDist(engine));
	}
	yrt::Histogram3DOwned histo2D{ssrb.getScanner2D()};
	histo2D.allocate();
	histo2D.clearProjections(0.0f);
	ssrb.rebinData(lm, histo2D);
	yrt::Histogram3DOwned histo2DTOF{ssrb.getScanner2D()};
	histo2DTOF.allocate();
	histo2DTOF.clearProjections(0.0f);
	ssrb.rebinData(lmTOF, histo2DTOF);
	REQUIRE(sumHistogram(histo2DTOF) == Approx(numEvents));
	REQUIRE(yrt::util::test::allclose(histo2D.getData().getRawPointer(),
	                                  histo2DTOF.getData().getRawPointer(),
	                                  histo2D.count()));
}
