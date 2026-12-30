/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/SinogramConverter.hpp"

#include "yrt-pet/datastruct/projection/ListMode.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Concurrency.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/ProgressDisplayMultiThread.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <vector>

#if BUILD_PYBIND11
#include <pybind11/pybind11.h>
namespace py = pybind11;

namespace yrt
{
void py_setup_sinogram_converter(py::module& m)
{
	using namespace sino;
	using pybind11::arg;

	m.def("fillSinoFromListMode", &fillFromListMode, arg("sino"), arg("lm"),
	      arg("num_threads") = -1,
	      "Accumulate list-mode events into a Sinogram3D in-place.");

	m.def(
	    "sinoFromHistogram3D",
	    [](const Histogram3D& h3d, const SinogramParams& params)
	    { return fromHistogram3D(h3d, params); }, arg("h3d"), arg("params"),
	    "Convert a Histogram3D to a new Sinogram3DOwned.");

	m.def(
	    "sinoFromHistogram",
	    [](const Histogram& histo, const SinogramParams& params, float scale,
	       float rMax) { return fromHistogram(histo, params, scale, rMax); },
	    arg("histo"), arg("params"), arg("scale") = 1.0f, arg("r_max") = -1.0f,
	    "Accumulate any Histogram (sensitivity, randoms) into a new "
	    "Sinogram3DOwned, without a Histogram3D in memory.");

	m.def(
	    "sinoToHistogram3D",
	    [](const Sinogram3D& sino) { return toHistogram3D(sino); }, arg("sino"),
	    "Convert a Sinogram3D to a new Histogram3DOwned.");
}
}  // namespace yrt
#endif  // BUILD_PYBIND11

namespace yrt::sino
{

void fillFromListMode(Sinogram3D& sino, const ListMode& lm, int numThreads)
{
	ASSERT_MSG(&sino.getScanner() == &lm.getScanner(),
	           "Sinogram3D and ListMode must share the same Scanner");

	sino.clearProjections(0.0f);
	float* sinoPtr = sino.getData().getRawPointer();
	const size_t numEvents = lm.count();
	const size_t nThreads = static_cast<size_t>(
	    numThreads <= 0 ? globals::getNumThreads() : numThreads);
	const Sinogram3D* sinoConst = &sino;
	const ListMode* lmConst = &lm;

	const bin_t sentinel = sino.sinoSize;
	util::parallelForChunked(
	    numEvents, nThreads,
	    [sinoConst, lmConst, sinoPtr, sentinel](bin_t ev, size_t /*tid*/)
	    {
		    const det_id_t d1 = lmConst->getDetector1(ev);
		    const det_id_t d2 = lmConst->getDetector2(ev);
		    const bin_t b = sinoConst->getBinIdFromDetPair(d1, d2);
		    if (b == sentinel)
			    return;
		    std::atomic_ref<float> slot(sinoPtr[b]);
		    slot += 1.0f;
	    });
}

std::unique_ptr<Sinogram3DOwned> fromHistogram3D(const Histogram3D& h3d,
                                                 const SinogramParams& params)
{
	auto sino = std::make_unique<Sinogram3DOwned>(h3d.getScanner(), params);
	sino->allocate();
	sino->clearProjections(0.0f);

	float* sinoPtr = sino->getData().getRawPointer();
	const size_t numH3DBins = h3d.count();
	const bin_t sentinel = sino->sinoSize;
	const Sinogram3DOwned* sinoConst = sino.get();
	const Histogram3D* h3dConst = &h3d;

	util::parallelForChunked(
	    numH3DBins, static_cast<size_t>(globals::getNumThreads()),
	    [sinoConst, h3dConst, sinoPtr, sentinel](bin_t hBin, size_t /*tid*/)
	    {
		    const float val = h3dConst->getProjectionValue(hBin);
		    if (val == 0.0f)
			    return;
		    const auto [d1, d2] = h3dConst->getDetectorPair(hBin);
		    if (d1 == d2)
			    return;
		    const bin_t b = sinoConst->getBinIdFromDetPair(d1, d2);
		    if (b == sentinel)
			    return;
		    std::atomic_ref<float> slot(sinoPtr[b]);
		    slot += val;
	    });

	return sino;
}

std::unique_ptr<Sinogram3DOwned> fromHistogram(const Histogram& histo,
                                               const SinogramParams& params,
                                               float scale, float rMax)
{
	const Scanner& scanner = histo.getScanner();
	auto sino = std::make_unique<Sinogram3DOwned>(scanner, params);
	sino->allocate();
	sino->clearProjections(0.0f);

	// Only used for its indexing, no memory is allocated
	const Histogram3DAlias histo3D{scanner};
	const size_t numRings = scanner.numRings;
	const size_t detsPerRing = scanner.detsPerRing;
	const size_t numDetsPerLayer = numRings * detsPerRing;
	const size_t planeSize = sino->numPhi * sino->numR;

	// The transaxial bin of a detector pair is the same for every ring pair if
	// the transaxial positions are the same in every ring
	for (size_t d = 0; d < scanner.getNumDets(); d++)
	{
		const size_t dRing0 =
		    (d / numDetsPerLayer) * numDetsPerLayer + d % detsPerRing;
		const Vector3D pos = scanner.getDetectorPos(d);
		const Vector3D pos0 = scanner.getDetectorPos(dRing0);
		ASSERT_MSG(std::abs(pos.x - pos0.x) < 1e-2f &&
		               std::abs(pos.y - pos0.y) < 1e-2f,
		           "The transaxial detector positions are not the same in "
		           "every ring");
	}

	// Transaxial detector pairs, as detectors of the first ring
	struct TransaxialPair
	{
		det_id_t d1, d2;
		uint32_t bin;   // phi * numR + r
		uint32_t flip;  // 1 if d2 is the end of the LOR along +phi
	};
	std::vector<TransaxialPair> pairs;
	pairs.reserve(histo3D.numPhi * histo3D.numR);
	for (coord_t phi = 0; phi < histo3D.numPhi; phi++)
	{
		for (coord_t r = 0; r < histo3D.numR; r++)
		{
			det_id_t d1, d2;
			histo3D.getDetPairFromCoords(r, phi, 0, d1, d2);
			if (d1 == d2)
			{
				continue;
			}
			const bin_t bin = sino->getBinIdFromDetPair(d1, d2) % planeSize;
			if (rMax >= 0.0f && std::abs(sino->getR(bin % sino->numR)) > rMax)
			{
				continue;
			}
			// Same convention as Sinogram3D::getBinIdFromDetPair
			const Vector3D pos1 = scanner.getDetectorPos(d1);
			const Vector3D pos2 = scanner.getDetectorPos(d2);
			const float dx = pos1.x - pos2.x;
			const float dy = pos1.y - pos2.y;
			const bool flip = (dy < 0.0f) || (dy == 0.0f && dx < 0.0f);
			pairs.push_back({d1, d2, static_cast<uint32_t>(bin),
			                 static_cast<uint32_t>(flip)});
		}
	}

	// One pair for each orientation, to find the plane of a ring pair
	std::array<const TransaxialPair*, 2> refPairs{nullptr, nullptr};
	for (const TransaxialPair& pair : pairs)
	{
		if (refPairs[pair.flip] == nullptr)
		{
			refPairs[pair.flip] = &pair;
		}
	}

	const size_t maxRingDiff =
	    std::min(params.maxRingDiff, static_cast<size_t>(scanner.maxRingDiff));
	std::vector<std::array<det_id_t, 2>> ringOffsets;
	for (size_t z1 = 0; z1 < numRings; z1++)
	{
		for (size_t z2 = 0; z2 < numRings; z2++)
		{
			if ((z1 > z2 ? z1 - z2 : z2 - z1) <= maxRingDiff)
			{
				ringOffsets.push_back(
				    {static_cast<det_id_t>(z1 * detsPerRing),
				     static_cast<det_id_t>(z2 * detsPerRing)});
			}
		}
	}

	const size_t numThreads = globals::getNumThreads();
	const bool hasMask = scanner.hasMask();
	float* sinoPtr = sino->getData().getRawPointer();
	const Sinogram3DOwned* sinoConst = sino.get();

	// Sum over the LORs of a ring pair, for each orientation
	std::vector<std::vector<double>> buffers(
	    numThreads, std::vector<double>(2 * planeSize));
	util::ProgressDisplayMultiThread progressBar(
	    static_cast<int>(numThreads), static_cast<int64_t>(ringOffsets.size()),
	    5);

	util::parallelForChunked(
	    ringOffsets.size(), numThreads,
	    [&](size_t i, size_t tid)
	    {
		    progressBar.incrementProgress(static_cast<int>(tid));
		    const auto [offset1, offset2] = ringOffsets[i];
		    std::vector<double>& buffer = buffers[tid];
		    std::fill(buffer.begin(), buffer.end(), 0.0);

		    for (const TransaxialPair& pair : pairs)
		    {
			    const det_id_t d1 = pair.d1 + offset1;
			    const det_id_t d2 = pair.d2 + offset2;
			    if (hasMask && (!scanner.isDetectorAllowed(d1) ||
			                    !scanner.isDetectorAllowed(d2)))
			    {
				    continue;
			    }
			    buffer[pair.flip * planeSize + pair.bin] +=
			        histo.getProjectionValueFromHistogramBin(
			            det_pair_t{d1, d2});
		    }

		    for (size_t flip = 0; flip < 2; flip++)
		    {
			    if (refPairs[flip] == nullptr)
			    {
				    continue;
			    }
			    const bin_t refBin = sinoConst->getBinIdFromDetPair(
			        refPairs[flip]->d1 + offset1, refPairs[flip]->d2 + offset2);
			    float* planePtr = sinoPtr + (refBin / planeSize) * planeSize;
			    for (size_t bin = 0; bin < planeSize; bin++)
			    {
				    const double value = buffer[flip * planeSize + bin];
				    if (value != 0.0)
				    {
					    std::atomic_ref<float> slot(planePtr[bin]);
					    slot += static_cast<float>(value * scale);
				    }
			    }
		    }
	    });

	return sino;
}

std::unique_ptr<Histogram3DOwned> toHistogram3D(const Sinogram3D& sino)
{
	auto h3d = std::make_unique<Histogram3DOwned>(sino.getScanner());
	h3d->allocate();
	h3d->clearProjections(0.0f);

	float* h3dPtr = h3d->getData().getRawPointer();
	const size_t numSinoBins = sino.count();
	const Sinogram3D* sinoConst = &sino;
	const Histogram3DOwned* h3dConst = h3d.get();

	util::parallelForChunked(
	    numSinoBins, static_cast<size_t>(globals::getNumThreads()),
	    [sinoConst, h3dConst, h3dPtr](bin_t sinoBin, size_t /*tid*/)
	    {
		    const float val = sinoConst->getProjectionValue(sinoBin);
		    if (val == 0.0f)
			    return;
		    const det_id_t d1 = sinoConst->getDetector1(sinoBin);
		    const det_id_t d2 = sinoConst->getDetector2(sinoBin);
		    if (d1 == d2)
			    return;
		    bin_t b;
		    try
		    {
			    b = h3dConst->getBinIdFromDetPair(d1, d2);
		    }
		    catch (...)
		    {
			    return;
		    }
		    std::atomic_ref<float> slot(h3dPtr[b]);
		    slot += val;
	    });

	return h3d;
}

}  // namespace yrt::sino
