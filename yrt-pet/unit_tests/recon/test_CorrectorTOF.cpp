/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "catch.hpp"

#include "../test_utils.hpp"
#include "yrt-pet/datastruct/projection/ListModeLUT.hpp"
#include "yrt-pet/geometry/Constants.hpp"
#include "yrt-pet/operators/TimeOfFlight.hpp"
#include "yrt-pet/recon/Corrector.hpp"
#include "yrt-pet/scatter/ScatterSpace.hpp"

#include <optional>
#include <random>

using namespace yrt;

namespace
{

constexpr size_t NumPlanes = 4;
constexpr size_t NumAngles = 16;

// Fill a scatter-space with a value that depends only on the TOF bin
void fillTOFProfile(ScatterSpace& scs, const std::vector<float>& values)
{
	REQUIRE(values.size() == scs.getNumTOFBins());
	for (size_t t = 0; t < scs.getNumTOFBins(); ++t)
	{
		for (size_t p1 = 0; p1 < NumPlanes; ++p1)
		{
			for (size_t a1 = 0; a1 < NumAngles; ++a1)
			{
				for (size_t p2 = 0; p2 < NumPlanes; ++p2)
				{
					for (size_t a2 = 0; a2 < NumAngles; ++a2)
					{
						scs.setValue(t, p1, a1, p2, a2, values[t]);
					}
				}
			}
		}
	}
}

// List-mode whose TOF values are +- the TOF bin centers of the scatter-space
std::unique_ptr<ListModeLUTOwned> makeListMode(const Scanner& scanner,
                                               const ScatterSpace& scs,
                                               size_t numEvents, bool withTOF,
                                               std::default_random_engine& rng)
{
	auto lm = std::make_unique<ListModeLUTOwned>(scanner, withTOF, false);
	lm->allocate(numEvents);
	std::uniform_int_distribution<det_id_t> detDist(
	    0, static_cast<det_id_t>(scanner.getNumDets() - 1));
	std::uniform_int_distribution<size_t> tofBinDist(
	    0, scs.getNumTOFBins() - 1);
	std::uniform_int_distribution<int> signDist(0, 1);
	for (size_t i = 0; i < numEvents; ++i)
	{
		lm->setTimestampOfEvent(i, static_cast<timestamp_t>(i));
		const det_id_t d1 = detDist(rng);
		det_id_t d2 = detDist(rng);
		if (d2 == d1)
		{
			d2 = static_cast<det_id_t>((d1 + 1) % scanner.getNumDets());
		}
		lm->setDetectorIdsOfEvent(i, d1, d2);
		if (withTOF)
		{
			const float tof = scs.getTOF_ps(tofBinDist(rng));
			lm->setTOFValueOfEvent(i, signDist(rng) ? tof : -tof);
		}
	}
	return lm;
}

size_t tofBinOfEvent(const ScatterSpace& scs, float tof_ps)
{
	return scs.getTOFBin(std::abs(tof_ps));
}

}  // namespace

TEST_CASE("corrector-tof-scatter", "[corrector][scatter]")
{
	const auto scanner = util::test::makeFakeScanner();
	std::default_random_engine rng(13);
	constexpr size_t NumEvents = 2000;

	constexpr size_t NumTOFBins = 5;
	constexpr float TOFWidth_ps = 250.f;
	ScatterSpace scsTOF(*scanner, NumTOFBins, NumPlanes, NumAngles);
	scsTOF.allocate();
	const std::vector<float> profile{0.5f, 2.0f, 1.0f, 0.25f, 0.1f};
	fillTOFProfile(scsTOF, profile);

	const float tofStep_mm =
	    scsTOF.getTOFBinStep_ps() * SPEED_OF_LIGHT_MM_PS_FLT * 0.5f;
	float integrated = 0.0f;
	for (const float v : profile)
	{
		integrated += 2.0f * v * tofStep_mm;
	}

	SECTION("tof-recon-reads-event-tof")
	{
		auto lm = makeListMode(*scanner, scsTOF, NumEvents, true, rng);
		Corrector corrector(*scanner);
		corrector.setScatterHistogram(&scsTOF);
		corrector.setTOF(TimeOfFlightHelper(TOFWidth_ps, 3));
		corrector.precomputeScatterEstimates(*lm);

		for (bin_t i = 0; i < NumEvents; ++i)
		{
			const size_t t = tofBinOfEvent(scsTOF, lm->getTOFValue(i));
			REQUIRE(corrector.getPrecomputedScatterEstimate(i) ==
			        Approx(profile[t]));
		}
	}

	SECTION("tof-bin-width-converts-to-per-bin")
	{
		constexpr float TOFBinWidth_ps = 12.2f;
		const TimeOfFlightHelper tofHelper(TOFWidth_ps, 3, TOFBinWidth_ps);
		const float binWidth_mm = tofHelper.getWeightUnit_mm();
		REQUIRE(binWidth_mm ==
		        Approx(TOFBinWidth_ps * SPEED_OF_LIGHT_MM_PS_FLT * 0.5f));
		auto lm = makeListMode(*scanner, scsTOF, NumEvents, true, rng);

		// TOF reconstruction: per event values in the unit of the bin
		Corrector corrector(*scanner);
		corrector.setScatterHistogram(&scsTOF);
		corrector.setTOF(tofHelper);
		REQUIRE(corrector.usesTOF());
		REQUIRE(corrector.getTOFHelper()->getWeightUnit_mm() ==
		        Approx(binWidth_mm));
		corrector.precomputeScatterEstimates(*lm);
		for (bin_t i = 0; i < NumEvents; ++i)
		{
			const size_t t = tofBinOfEvent(scsTOF, lm->getTOFValue(i));
			REQUIRE(corrector.getPrecomputedScatterEstimate(i) ==
			        Approx(profile[t] * binWidth_mm));
		}

		// Non-TOF reconstruction: the integral does not depend on the unit
		corrector.setTOF(std::nullopt);
		REQUIRE(!corrector.usesTOF());
		REQUIRE(corrector.getTOFHelper() == nullptr);
		corrector.precomputeScatterEstimates(*lm);
		for (bin_t i = 0; i < NumEvents; ++i)
		{
			REQUIRE(corrector.getPrecomputedScatterEstimate(i) ==
			        Approx(integrated));
		}
	}

	SECTION("non-tof-recon-integrates-over-tof")
	{
		auto lm = makeListMode(*scanner, scsTOF, NumEvents, true, rng);
		Corrector corrector(*scanner);
		corrector.setScatterHistogram(&scsTOF);
		corrector.setTOF(std::nullopt);
		corrector.precomputeScatterEstimates(*lm);

		for (bin_t i = 0; i < NumEvents; ++i)
		{
			REQUIRE(corrector.getPrecomputedScatterEstimate(i) ==
			        Approx(integrated));
		}
	}

	SECTION("data-without-tof-integrates-over-tof")
	{
		auto lm = makeListMode(*scanner, scsTOF, NumEvents, false, rng);
		Corrector corrector(*scanner);
		corrector.setScatterHistogram(&scsTOF);
		corrector.setTOF(TimeOfFlightHelper(TOFWidth_ps, 3));
		corrector.precomputeScatterEstimates(*lm);

		for (bin_t i = 0; i < NumEvents; ++i)
		{
			REQUIRE(corrector.getPrecomputedScatterEstimate(i) ==
			        Approx(integrated));
		}
	}

	SECTION("detector-order-and-tof-sign")
	{
		// Values that vary in space and TOF
		ScatterSpace scs(*scanner, NumTOFBins, NumPlanes, NumAngles);
		scs.allocate();
		std::uniform_real_distribution<float> valueDist(0.1f, 1.0f);
		for (size_t i = 0; i < scs.getSizeTotal(); ++i)
		{
			scs.setValueFlat(i, valueDist(rng));
		}

		auto lm = makeListMode(*scanner, scs, NumEvents, true, rng);
		auto lmSwapped = std::make_unique<ListModeLUTOwned>(*scanner, true,
		                                                    false);
		lmSwapped->allocate(NumEvents);
		for (bin_t i = 0; i < NumEvents; ++i)
		{
			lmSwapped->setTimestampOfEvent(i, lm->getTimestamp(i));
			lmSwapped->setDetectorIdsOfEvent(i, lm->getDetector2(i),
			                                 lm->getDetector1(i));
			lmSwapped->setTOFValueOfEvent(i, -lm->getTOFValue(i));
		}

		Corrector corrector(*scanner);
		corrector.setScatterHistogram(&scs);
		corrector.setTOF(TimeOfFlightHelper(TOFWidth_ps, 3));
		corrector.precomputeScatterEstimates(*lm);
		std::vector<float> values(NumEvents);
		for (bin_t i = 0; i < NumEvents; ++i)
		{
			values[i] = corrector.getPrecomputedScatterEstimate(i);
		}

		corrector.precomputeScatterEstimates(*lmSwapped);
		for (bin_t i = 0; i < NumEvents; ++i)
		{
			REQUIRE(corrector.getPrecomputedScatterEstimate(i) ==
			        Approx(values[i]));
		}
	}

	SECTION("single-tof-bin-unchanged")
	{
		ScatterSpace scs(*scanner, 1, NumPlanes, NumAngles);
		scs.allocate();
		scs.clearProjections(3.0f);

		for (const bool useTOF : {false, true})
		{
			auto lm = makeListMode(*scanner, scsTOF, NumEvents, true, rng);
			Corrector corrector(*scanner);
			corrector.setScatterHistogram(&scs);
			if (useTOF)
			{
				corrector.setTOF(TimeOfFlightHelper(TOFWidth_ps, 3));
			}
			else
			{
				corrector.setTOF(std::nullopt);
			}
			corrector.precomputeScatterEstimates(*lm);
			for (bin_t i = 0; i < NumEvents; ++i)
			{
				REQUIRE(corrector.getPrecomputedScatterEstimate(i) ==
				        Approx(3.0f));
			}
		}
	}
}
