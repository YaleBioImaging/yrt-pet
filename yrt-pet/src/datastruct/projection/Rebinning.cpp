/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/Rebinning.hpp"

#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/datastruct/projection/Histogram.hpp"
#include "yrt-pet/datastruct/projection/ProjectionData.hpp"
#include "yrt-pet/datastruct/projection/ProjectionList.hpp"
#include "yrt-pet/datastruct/scanner/DetCoord.hpp"
#include "yrt-pet/datastruct/scanner/DetectorMask.hpp"
#include "yrt-pet/operators/ProjectorSiddon.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Concurrency.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/ProgressDisplayMultiThread.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"
#include "yrt-pet/utils/Tools.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <typeinfo>

#if BUILD_PYBIND11
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace py::literals;

namespace yrt
{
void py_setup_rebinning(py::module& m)
{
	py::enum_<RebinType>(m, "RebinType")
	    .value("DATA", RebinType::DATA)
	    .value("ADDITIVE", RebinType::ADDITIVE)
	    .value("SENSITIVITY", RebinType::SENSITIVITY)
	    .export_values();

	auto c_params = py::class_<RebinParams>(m, "RebinParams");
	c_params.def(py::init<>());
	c_params.def(py::init([](int maxRingDiff, bool evenPlanes)
	                      { return RebinParams{maxRingDiff, evenPlanes}; }),
	             "max_ring_diff"_a = -1, "even_planes"_a = true);
	c_params.def_readwrite("maxRingDiff", &RebinParams::maxRingDiff);
	c_params.def_readwrite("evenPlanes", &RebinParams::evenPlanes);

	auto c = py::class_<SSRB>(m, "SSRB");
	c.def(py::init<const Scanner&, const RebinParams&>(), "scanner_3d"_a,
	      "params"_a = RebinParams{}, py::keep_alive<1, 2>());
	c.def(py::init<const Scanner&, const Scanner&, const RebinParams&>(),
	      "scanner_3d"_a, "scanner_2d"_a, "params"_a = RebinParams{},
	      py::keep_alive<1, 2>(), py::keep_alive<1, 3>());
	c.def_static("createRebinnedScanner", &SSRB::createRebinnedScanner,
	             "scanner_3d"_a, "even_planes"_a = true);
	c.def("getScanner3D", &SSRB::getScanner3D,
	      py::return_value_policy::reference_internal);
	c.def("getScanner2D", &SSRB::getScanner2D,
	      py::return_value_policy::reference_internal);
	c.def("getParams", &SSRB::getParams);
	c.def("getMaxRingDiff", &SSRB::getMaxRingDiff);
	c.def("getNumPlanes", &SSRB::getNumPlanes);
	c.def("getPlaneZ", &SSRB::getPlaneZ, "plane"_a);
	c.def("getImageParams", &SSRB::getImageParams, "trans_params"_a);
	c.def(
	    "getDetectorCoords",
	    [](const SSRB& self, det_id_t det)
	    {
		    coord_t posInRing, ring, doi;
		    self.getDetectorCoords(det, posInRing, ring, doi);
		    return py::make_tuple(posInRing, ring, doi);
	    },
	    "det"_a, "Returns (position in ring, ring, doi layer)");
	c.def("getRebinnedDetector", &SSRB::getRebinnedDetector, "pos_in_ring"_a,
	      "plane"_a, "doi"_a);
	c.def(
	    "getRebinnedDetPair",
	    [](const SSRB& self, det_id_t d1, det_id_t d2, coord_t plane)
	    {
		    const auto [dv1, dv2] = self.getRebinnedDetPair(d1, d2, plane);
		    return py::make_tuple(dv1, dv2);
	    },
	    "d1"_a, "d2"_a, "plane"_a);
	c.def("isPairAccepted", &SSRB::isPairAccepted, "d1"_a, "d2"_a);
	c.def("getPlane", &SSRB::getPlane, "d1"_a, "d2"_a);
	c.def("getPathLengthFactor", &SSRB::getPathLengthFactor, "d1"_a, "d2"_a);
	c.def("rebinData", &SSRB::rebinData, "dat"_a, "histo_out"_a,
	      "detector_mask"_a = nullptr);
	c.def("rebinAdditive", &SSRB::rebinAdditive, "dat"_a, "histo_out"_a,
	      "detector_mask"_a = nullptr);
	c.def("rebinSensitivity", &SSRB::rebinSensitivity, "histo_out"_a,
	      "sensitivity"_a = nullptr, "invert_sensitivity"_a = false,
	      "acf"_a = nullptr, "att_image"_a = nullptr,
	      "detector_mask"_a = nullptr, "precompute_acf"_a = false,
	      "use_gpu"_a = false);
	c.def("writeRebinnedScanner", &SSRB::writeRebinnedScanner, "fname"_a);
	c.def("checkRebinnedScannerFile", &SSRB::checkRebinnedScannerFile,
	      "fname"_a);
}
}  // namespace yrt
#endif

namespace yrt
{

namespace
{
// Stop at the first exception and rethrow
template <typename Func>
void parallelForSafe(size_t total, size_t numThreads, Func fn)
{
	std::atomic<bool> failed{false};
	std::exception_ptr error = nullptr;
	std::mutex errorMutex;
	util::parallelForChunked(total, numThreads,
	                         [&](size_t i, size_t tid)
	                         {
		                         if (failed.load(std::memory_order_relaxed))
		                         {
			                         return;
		                         }
		                         try
		                         {
			                         fn(i, tid);
		                         }
		                         catch (...)
		                         {
			                         std::lock_guard lock{errorMutex};
			                         if (!failed.exchange(true))
			                         {
				                         error = std::current_exception();
			                         }
		                         }
	                         });
	if (error != nullptr)
	{
		std::rethrow_exception(error);
	}
}

void atomicAdd(float* ptr, float value)
{
	std::atomic_ref<float> ref(*ptr);
	ref += value;
}
}  // namespace

RebinType getRebinType(const std::string& rebinType)
{
	if (rebinType == "data")
	{
		return RebinType::DATA;
	}
	if (rebinType == "additive")
	{
		return RebinType::ADDITIVE;
	}
	if (rebinType == "sensitivity")
	{
		return RebinType::SENSITIVITY;
	}
	throw std::invalid_argument("Unknown rebinning type \"" + rebinType +
	                            "\". Possible values: data, additive, "
	                            "sensitivity");
}

std::string getRebinTypeName(RebinType rebinType)
{
	switch (rebinType)
	{
	case RebinType::DATA: return "data";
	case RebinType::ADDITIVE: return "additive";
	case RebinType::SENSITIVITY: return "sensitivity";
	}
	return "";
}

SSRB::SSRB(const Scanner& pr_scanner3D, const RebinParams& pr_params)
    : mr_scanner3D(pr_scanner3D), m_params(pr_params)
{
	mp_scanner2DOwned =
	    createRebinnedScanner(mr_scanner3D, m_params.evenPlanes);
	mp_scanner2D = mp_scanner2DOwned.get();
	setup();
}

SSRB::SSRB(const Scanner& pr_scanner3D, const Scanner& pr_scanner2D,
           const RebinParams& pr_params)
    : mr_scanner3D(pr_scanner3D),
      mp_scanner2D(&pr_scanner2D),
      m_params(pr_params)
{
	setup();
}

std::unique_ptr<Scanner> SSRB::createRebinnedScanner(const Scanner& scanner3D,
                                                     bool evenPlanes)
{
	const size_t numRings = scanner3D.numRings;
	const size_t detsPerRing = scanner3D.detsPerRing;
	const size_t numDOI = scanner3D.numDOI;
	const size_t numPlanes = 2 * numRings - 1;
	ASSERT_MSG(scanner3D.getNumDets() == scanner3D.getExpectedNumDets(),
	           "Unexpected number of detectors in the 3D scanner");

	auto scanner2D = std::make_unique<Scanner>(
	    scanner3D.scannerName + "_ssrb", scanner3D.axialFOV,
	    scanner3D.crystalSize_z, scanner3D.crystalSize_trans,
	    scanner3D.crystalDepth, scanner3D.scannerRadius, detsPerRing, numPlanes,
	    numDOI, 0, scanner3D.minAngDiff, scanner3D.detsPerBlock);
	scanner2D->energyResolution = scanner3D.energyResolution;
	scanner2D->energyLLD = scanner3D.energyLLD;

	// Plane k sits between rings floor(k/2) and ceil(k/2), or at k/(2N-2) of
	// the way between the first and last rings with evenly spaced planes
	auto detCoord = std::make_shared<DetCoordOwned>();
	detCoord->allocate(numPlanes * detsPerRing * numDOI);
	for (size_t doi = 0; doi < numDOI; doi++)
	{
		for (size_t plane = 0; plane < numPlanes; plane++)
		{
			const size_t r1 = plane / 2;
			const size_t r2 = (plane + 1) / 2;
			for (size_t c = 0; c < detsPerRing; c++)
			{
				const det_id_t dA = c + (r1 + doi * numRings) * detsPerRing;
				const det_id_t dB = c + (r2 + doi * numRings) * detsPerRing;
				const det_id_t dOut =
				    c + (plane + doi * numPlanes) * detsPerRing;
				Vector3D pos = (scanner3D.getDetectorPos(dA) +
				                scanner3D.getDetectorPos(dB)) *
				               0.5f;
				if (evenPlanes && numPlanes > 1)
				{
					const float zFirst =
					    scanner3D
					        .getDetectorPos(c + doi * numRings * detsPerRing)
					        .z;
					const float zLast =
					    scanner3D
					        .getDetectorPos(c +
					                        (numRings - 1 + doi * numRings) *
					                            detsPerRing)
					        .z;
					pos.z = zFirst + (zLast - zFirst) *
					                     static_cast<float>(plane) /
					                     static_cast<float>(numPlanes - 1);
				}
				const Vector3D orient = (scanner3D.getDetectorOrient(dA) +
				                         scanner3D.getDetectorOrient(dB)) *
				                        0.5f;
				detCoord->setXpos(dOut, pos.x);
				detCoord->setYpos(dOut, pos.y);
				detCoord->setZpos(dOut, pos.z);
				detCoord->setXorient(dOut, orient.x);
				detCoord->setYorient(dOut, orient.y);
				detCoord->setZorient(dOut, orient.z);
			}
		}
	}
	scanner2D->setDetectorSetup(detCoord);
	return scanner2D;
}

void SSRB::setup()
{
	ASSERT(mp_scanner2D != nullptr);
	ASSERT_MSG(mp_scanner2D->numRings == 2 * mr_scanner3D.numRings - 1,
	           "The 2.5D scanner must have 2N-1 rings, N being the number of "
	           "rings of the 3D scanner");
	ASSERT_MSG(mp_scanner2D->detsPerRing == mr_scanner3D.detsPerRing,
	           "Mismatch in the number of detectors per ring between the 3D "
	           "and the 2.5D scanners");
	ASSERT_MSG(mp_scanner2D->numDOI == mr_scanner3D.numDOI,
	           "Mismatch in the number of DOI layers between the 3D and the "
	           "2.5D scanners");
	ASSERT_MSG(mp_scanner2D->maxRingDiff == 0,
	           "The 2.5D scanner must have a maximum ring difference of 0");

	if (m_params.maxRingDiff < 0)
	{
		m_maxRingDiff = static_cast<int>(mr_scanner3D.maxRingDiff);
	}
	else
	{
		m_maxRingDiff = std::min(m_params.maxRingDiff,
		                         static_cast<int>(mr_scanner3D.maxRingDiff));
	}

	const size_t numPlanes = getNumPlanes();
	m_planeZ.resize(numPlanes);
	for (size_t plane = 0; plane < numPlanes; plane++)
	{
		m_planeZ[plane] =
		    mp_scanner2D->getDetectorPos(plane * mp_scanner2D->detsPerRing).z;
	}

	// Plane closest to the middle of each ring pair, among all the planes.
	// Equal to r1 + r2 when the rings are evenly spaced, not always when
	// there are gaps between blocks or with evenly spaced planes
	const size_t numRings = mr_scanner3D.numRings;
	const size_t detsPerRing = mr_scanner3D.detsPerRing;
	m_planeOfRingPair.resize(numRings * numRings);
	for (size_t r1 = 0; r1 < numRings; r1++)
	{
		const float z1 = mr_scanner3D.getDetectorPos(r1 * detsPerRing).z;
		for (size_t r2 = 0; r2 < numRings; r2++)
		{
			const float z2 = mr_scanner3D.getDetectorPos(r2 * detsPerRing).z;
			const float zMid = 0.5f * (z1 + z2);
			coord_t bestPlane = r1 + r2;
			float bestDist = std::abs(m_planeZ[bestPlane] - zMid);
			for (coord_t plane = 0; plane < numPlanes; plane++)
			{
				const float dist = std::abs(m_planeZ[plane] - zMid);
				if (dist < bestDist - 1e-4f)
				{
					bestDist = dist;
					bestPlane = plane;
				}
			}
			m_planeOfRingPair[r1 * numRings + r2] = bestPlane;
		}
	}

	// Crystal pairs present in the 2.5D histogram: those of the minimum angle
	// difference of the 2.5D scanner. The input data can contain others
	const Histogram3DAlias histo2D{*mp_scanner2D};
	m_crystalPairInHisto.assign(detsPerRing * detsPerRing, false);
	for (coord_t phi = 0; phi < histo2D.numPhi; phi++)
	{
		for (coord_t r = 0; r < histo2D.numR; r++)
		{
			det_id_t d1, d2;
			histo2D.getDetPairFromCoords(r, phi, 0, d1, d2);
			const size_t c1 = d1 % detsPerRing;
			const size_t c2 = d2 % detsPerRing;
			m_crystalPairInHisto[c1 * detsPerRing + c2] = true;
			m_crystalPairInHisto[c2 * detsPerRing + c1] = true;
		}
	}
}

const Scanner& SSRB::getScanner3D() const
{
	return mr_scanner3D;
}

const Scanner& SSRB::getScanner2D() const
{
	return *mp_scanner2D;
}

const RebinParams& SSRB::getParams() const
{
	return m_params;
}

int SSRB::getMaxRingDiff() const
{
	return m_maxRingDiff;
}

size_t SSRB::getNumPlanes() const
{
	return mp_scanner2D->numRings;
}

float SSRB::getPlaneZ(coord_t plane) const
{
	return m_planeZ.at(plane);
}

ImageParams SSRB::getImageParams(const ImageParams& transParams) const
{
	const size_t numPlanes = getNumPlanes();
	ASSERT_MSG(numPlanes > 1, "Not enough planes");
	const float spacing =
	    (m_planeZ[numPlanes - 1] - m_planeZ[0]) / (numPlanes - 1);
	for (size_t plane = 1; plane < numPlanes; plane++)
	{
		ASSERT_MSG(std::abs(m_planeZ[plane] - m_planeZ[plane - 1] - spacing) <
		               1e-3f,
		           "The planes are not evenly spaced: no regular image grid "
		           "has one slice per plane");
	}
	return ImageParams{transParams.nx,
	                   transParams.ny,
	                   static_cast<ssize_t>(numPlanes),
	                   transParams.length_x,
	                   transParams.length_y,
	                   std::abs(spacing) * numPlanes,
	                   transParams.off_x,
	                   transParams.off_y,
	                   0.5f * (m_planeZ[0] + m_planeZ[numPlanes - 1])};
}

void SSRB::getDetectorCoords(det_id_t det, coord_t& posInRing, coord_t& ring,
                             coord_t& doi) const
{
	const size_t detsPerRing = mr_scanner3D.detsPerRing;
	const size_t detsPerDOI = detsPerRing * mr_scanner3D.numRings;
	doi = det / detsPerDOI;
	const size_t detInDOI = det % detsPerDOI;
	ring = detInDOI / detsPerRing;
	posInRing = detInDOI % detsPerRing;
}

det_id_t SSRB::getRebinnedDetector(coord_t posInRing, coord_t plane,
                                   coord_t doi) const
{
	return posInRing +
	       (plane + doi * getNumPlanes()) * mp_scanner2D->detsPerRing;
}

det_pair_t SSRB::getRebinnedDetPair(det_id_t d1, det_id_t d2,
                                    coord_t plane) const
{
	coord_t c1, r1, doi1, c2, r2, doi2;
	getDetectorCoords(d1, c1, r1, doi1);
	getDetectorCoords(d2, c2, r2, doi2);
	return {getRebinnedDetector(c1, plane, doi1),
	        getRebinnedDetector(c2, plane, doi2)};
}

bool SSRB::isPairAccepted(det_id_t d1, det_id_t d2) const
{
	if (d1 == d2)
	{
		return false;
	}
	coord_t c1, r1, doi1, c2, r2, doi2;
	getDetectorCoords(d1, c1, r1, doi1);
	getDetectorCoords(d2, c2, r2, doi2);
	const int ringDiff = std::abs(static_cast<int>(r1) - static_cast<int>(r2));
	return ringDiff <= m_maxRingDiff &&
	       m_crystalPairInHisto[c1 * mr_scanner3D.detsPerRing + c2];
}

coord_t SSRB::getPlane(det_id_t d1, det_id_t d2) const
{
	coord_t c1, r1, doi1, c2, r2, doi2;
	getDetectorCoords(d1, c1, r1, doi1);
	getDetectorCoords(d2, c2, r2, doi2);
	return m_planeOfRingPair[r1 * mr_scanner3D.numRings + r2];
}

float SSRB::getPathLengthFactor(det_id_t d1, det_id_t d2) const
{
	const Vector3D diff =
	    mr_scanner3D.getDetectorPos(d2) - mr_scanner3D.getDetectorPos(d1);
	const float transLength = std::sqrt(diff.x * diff.x + diff.y * diff.y);
	if (transLength <= 0.0f)
	{
		return 1.0f;
	}
	return diff.getNorm() / transLength;
}

std::unique_ptr<DetectorMask>
    SSRB::gatherMask(const DetectorMask* pp_detectorMask) const
{
	auto detMask = std::make_unique<DetectorMask>(mr_scanner3D.getNumDets());
	if (pp_detectorMask != nullptr)
	{
		detMask->logicalAndWithOther(*pp_detectorMask);
	}
	const auto detectorSetup = mr_scanner3D.getDetectorSetup();
	if (detectorSetup->hasMask())
	{
		detMask->logicalAndWithOther(detectorSetup->getMask());
	}
	if (detMask->areAllDetectorsEnabled())
	{
		return nullptr;
	}
	return detMask;
}

void SSRB::checkInput(const ProjectionData& dat,
                      const Histogram3D& histoOut) const
{
	ASSERT_MSG(dat.getScanner().getNumDets() == mr_scanner3D.getNumDets(),
	           "The input data does not match the 3D scanner");
	ASSERT_MSG(histoOut.getScanner().getNumDets() == mp_scanner2D->getNumDets(),
	           "The output histogram does not match the 2.5D scanner");
	ASSERT_MSG(histoOut.isMemoryValid(), "Output histogram not allocated");
	ASSERT_MSG(!dat.hasArbitraryLORs() && !dat.hasMotion(),
	           "Rebinning requires LORs defined by detector pairs (no motion "
	           "correction)");
}

void SSRB::rebinData(const ProjectionData& dat, Histogram3D& histoOut,
                     const DetectorMask* pp_detectorMask) const
{
	checkInput(dat, histoOut);
	const auto detMask = gatherMask(pp_detectorMask);
	const DetectorMask* detMask_ptr = detMask.get();

	float* histoOut_ptr = histoOut.getData().getRawPointer();
	const Histogram3D* histoOut_constptr = &histoOut;
	const size_t numBins = dat.count();
	if (numBins == 0)
	{
		return;
	}
	const size_t numThreads = globals::getNumThreads();
	util::ProgressDisplayMultiThread progressBar(numThreads, numBins, 5);

	parallelForSafe(numBins, numThreads,
	                [&](bin_t bin, size_t tid)
	                {
		                progressBar.incrementProgress(tid);
		                const float value = dat.getProjectionValue(bin);
		                if (value == 0.0f)
		                {
			                return;
		                }
		                const auto [d1, d2] = dat.getDetectorPair(bin);
		                if (detMask_ptr != nullptr &&
		                    (!detMask_ptr->isDetectorEnabled(d1) ||
		                     !detMask_ptr->isDetectorEnabled(d2)))
		                {
			                return;
		                }
		                if (!isPairAccepted(d1, d2))
		                {
			                return;
		                }
		                const auto [dv1, dv2] =
		                    getRebinnedDetPair(d1, d2, getPlane(d1, d2));
		                const bin_t binOut =
		                    histoOut_constptr->getBinIdFromDetPair(dv1, dv2);
		                atomicAdd(histoOut_ptr + binOut, value);
	                });
}

void SSRB::rebinAdditive(const ProjectionData& dat, Histogram3D& histoOut,
                         const DetectorMask* pp_detectorMask) const
{
	// Histograms without bins (e.g. randoms from singles rates) give a value
	// for any detector pair: loop over all the LORs of the 3D scanner
	const auto* his = dynamic_cast<const Histogram*>(&dat);
	if (his != nullptr && dat.count() == 0)
	{
		rebinAllLORs(*his, histoOut, pp_detectorMask);
		return;
	}
	// The additive terms (in counts) follow the same path as the data
	rebinData(dat, histoOut, pp_detectorMask);
}

void SSRB::rebinAllLORs(const Histogram& his, Histogram3D& histoOut,
                        const DetectorMask* pp_detectorMask) const
{
	checkInput(his, histoOut);
	const auto detMask = gatherMask(pp_detectorMask);
	const DetectorMask* detMask_ptr = detMask.get();

	const Histogram3DAlias histo3D{mr_scanner3D};
	float* histoOut_ptr = histoOut.getData().getRawPointer();
	const Histogram3D* histoOut_constptr = &histoOut;
	const size_t numBins = histo3D.count();
	if (numBins == 0)
	{
		return;
	}
	const size_t numThreads = globals::getNumThreads();
	util::ProgressDisplayMultiThread progressBar(numThreads, numBins, 5);

	parallelForSafe(numBins, numThreads,
	                [&](bin_t bin, size_t tid)
	                {
		                progressBar.incrementProgress(tid);
		                const det_pair_t detPair =
		                    histo3D.getDetPairFromBinId(bin);
		                const auto [d1, d2] = detPair;
		                if (detMask_ptr != nullptr &&
		                    (!detMask_ptr->isDetectorEnabled(d1) ||
		                     !detMask_ptr->isDetectorEnabled(d2)))
		                {
			                return;
		                }
		                if (!isPairAccepted(d1, d2))
		                {
			                return;
		                }
		                const float value =
		                    his.getProjectionValueFromHistogramBin(detPair);
		                if (value == 0.0f)
		                {
			                return;
		                }
		                const auto [dv1, dv2] =
		                    getRebinnedDetPair(d1, d2, getPlane(d1, d2));
		                const bin_t binOut =
		                    histoOut_constptr->getBinIdFromDetPair(dv1, dv2);
		                atomicAdd(histoOut_ptr + binOut, value);
	                });
}

void SSRB::rebinSensitivity(Histogram3D& histoOut,
                            const Histogram* pp_sensitivity,
                            bool invertSensitivity, const Histogram* pp_acf,
                            const Image* pp_attImage,
                            const DetectorMask* pp_detectorMask,
                            bool precomputeACF, bool useGPU) const
{
	ASSERT_MSG(histoOut.getScanner().getNumDets() == mp_scanner2D->getNumDets(),
	           "The output histogram does not match the 2.5D scanner");
	ASSERT_MSG(histoOut.isMemoryValid(), "Output histogram not allocated");
	ASSERT_MSG(pp_acf == nullptr || pp_attImage == nullptr,
	           "Provide either an ACF histogram or an attenuation image");
	ASSERT_MSG(!useGPU || precomputeACF,
	           "The GPU is only used to precompute the ACF");

	const auto detMask = gatherMask(pp_detectorMask);
	const DetectorMask* detMask_ptr = detMask.get();

	// LORs to loop over: those of the sensitivity histogram, else of the ACF
	// histogram, else every LOR of the 3D scanner.
	const Histogram3DAlias histo3D{mr_scanner3D};
	const ProjectionData* lorSource = &histo3D;
	if (pp_sensitivity != nullptr)
	{
		lorSource = pp_sensitivity;
	}
	else if (pp_acf != nullptr)
	{
		lorSource = pp_acf;
	}
	const bool acfIsSource = lorSource == pp_acf;
	// Same histogram type and size as the LOR source: read the ACF by bin
	const bool acfSameBins = pp_acf != nullptr && !acfIsSource &&
	                         pp_acf->count() == lorSource->count() &&
	                         typeid(*pp_acf) == typeid(*lorSource);

	// ACF of every LOR of the source, by forward projection of the
	// attenuation image
	std::unique_ptr<ProjectionListOwned> acfPrecomputed = nullptr;
	if (pp_attImage != nullptr && precomputeACF)
	{
		acfPrecomputed = std::make_unique<ProjectionListOwned>(lorSource);
		acfPrecomputed->allocate();
		acfPrecomputed->clearProjections(0.0f);
		util::forwProject(mr_scanner3D, *pp_attImage, *acfPrecomputed,
		                  ProjectorType::SIDDON, useGPU);
		util::convertProjectionValuesToACF(*acfPrecomputed);
	}
	const ProjectionListOwned* acfPrecomputed_ptr = acfPrecomputed.get();

	// Exceptions cannot leave the threads: keep the first one and rethrow
	std::atomic<bool> failed{false};
	std::string errorMessage;
	std::mutex errorMutex;

	float* histoOut_ptr = histoOut.getData().getRawPointer();
	const Histogram3D* histoOut_constptr = &histoOut;
	const size_t numBins = lorSource->count();
	if (numBins == 0)
	{
		return;
	}
	const size_t numThreads = globals::getNumThreads();
	util::ProgressDisplayMultiThread progressBar(numThreads, numBins, 5);

	parallelForSafe(
	    numBins, numThreads,
	    [&](bin_t bin, size_t tid)
	    {
		    progressBar.incrementProgress(tid);
		    const det_pair_t detPair = lorSource->getDetectorPair(bin);
		    const auto [d1, d2] = detPair;
		    if (detMask_ptr != nullptr &&
		        (!detMask_ptr->isDetectorEnabled(d1) ||
		         !detMask_ptr->isDetectorEnabled(d2)))
		    {
			    return;
		    }
		    if (!isPairAccepted(d1, d2))
		    {
			    return;
		    }

		    float sens = 1.0f;
		    if (pp_sensitivity != nullptr)
		    {
			    sens = pp_sensitivity->getProjectionValue(bin);
			    if (invertSensitivity && sens != 0.0f)
			    {
				    sens = 1.0f / sens;
			    }
		    }
		    if (sens == 0.0f)
		    {
			    return;
		    }

		    float acf = 1.0f;
		    if (acfIsSource || acfSameBins)
		    {
			    acf = pp_acf->getProjectionValue(bin);
		    }
		    else if (pp_acf != nullptr)
		    {
			    try
			    {
				    acf = pp_acf->getProjectionValueFromHistogramBin(detPair);
			    }
			    catch (const std::exception& e)
			    {
				    if (!failed.exchange(true))
				    {
					    std::lock_guard lock{errorMutex};
					    errorMessage = "ACF histogram, detector pair (" +
					                   std::to_string(d1) + ", " +
					                   std::to_string(d2) + "): " + e.what();
				    }
				    return;
			    }
		    }
		    else if (acfPrecomputed_ptr != nullptr)
		    {
			    acf = acfPrecomputed_ptr->getProjectionValue(bin);
		    }
		    else if (pp_attImage != nullptr)
		    {
			    const Line3D lor{mr_scanner3D.getDetectorPos(d1),
			                     mr_scanner3D.getDetectorPos(d2)};
			    const float att =
			        ProjectorSiddon::singleForwardProjection(pp_attImage, lor);
			    acf = util::getAttenuationCoefficientFactor(att);
		    }

		    const float value = sens * acf * getPathLengthFactor(d1, d2);
		    if (value == 0.0f)
		    {
			    return;
		    }

		    const auto [dv1, dv2] =
		        getRebinnedDetPair(d1, d2, getPlane(d1, d2));
		    const bin_t binOut =
		        histoOut_constptr->getBinIdFromDetPair(dv1, dv2);
		    atomicAdd(histoOut_ptr + binOut, value);
	    });
	if (failed)
	{
		throw std::runtime_error("Rebinning of the sensitivity failed: " +
		                         errorMessage);
	}
}

json SSRB::getParamsJSON() const
{
	json j;
	j["source_scanner"] = mr_scanner3D.scannerName;
	j["source_num_rings"] = mr_scanner3D.numRings;
	j["max_ring_diff"] = m_maxRingDiff;
	j["even_planes"] = m_params.evenPlanes;
	return j;
}

void SSRB::writeRebinnedScanner(const std::string& fname) const
{
	mp_scanner2D->writeToFile(fname);

	// Add the rebinning parameters
	std::ifstream fileIn(fname);
	json j = json::parse(fileIn);
	fileIn.close();
	j["rebin"] = getParamsJSON();
	std::ofstream fileOut(fname);
	fileOut << std::setw(4) << j << std::endl;
}

void SSRB::checkRebinnedScannerFile(const std::string& fname) const
{
	std::ifstream fileIn(fname);
	if (!fileIn.good())
	{
		throw std::invalid_argument("Cannot open the 2.5D scanner file " +
		                            fname);
	}
	const json j = json::parse(fileIn);
	if (!j.contains("rebin"))
	{
		throw std::invalid_argument(
		    "The scanner file " + fname +
		    " has no \"rebin\" block. It was not created by the rebinning");
	}
	const json& jFile = j.at("rebin");
	const json jCurrent = getParamsJSON();

	std::string mismatch;
	if (jFile.at("source_num_rings") != jCurrent.at("source_num_rings"))
	{
		mismatch += " source_num_rings";
	}
	if (jFile.at("max_ring_diff") != jCurrent.at("max_ring_diff"))
	{
		mismatch += " max_ring_diff";
	}
	if (jFile.value("even_planes", false) != m_params.evenPlanes)
	{
		mismatch += " even_planes";
	}
	// Files from the TOF-assisted rebinning (no longer supported)
	if (jFile.value("tof", false))
	{
		mismatch += " tof";
	}
	if (!mismatch.empty())
	{
		throw std::invalid_argument(
		    "The rebinning parameters do not match the ones used to create " +
		    fname + ":" + mismatch +
		    ". All the histograms used in a reconstruction must be rebinned "
		    "with the same parameters.");
	}
}

}  // namespace yrt
