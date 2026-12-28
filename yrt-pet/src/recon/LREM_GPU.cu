/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/LREM_GPU.cuh"

#include "yrt-pet/datastruct/image/ImageDevice.cuh"
#include "yrt-pet/operators/DeviceSynchronized.cuh"
#include "yrt-pet/operators/OperatorProjectorDevice.cuh"
#include "yrt-pet/operators/SiddonKernels.cuh"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/GPUUtils.cuh"
#include "yrt-pet/utils/Tools.hpp"

#if BUILD_PYBIND11
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_lrem_gpu(pybind11::module& m)
{
	auto c = py::class_<LREM_GPU, LREM, OSEM_GPU>(m, "LREM_GPU");
	c.def("setUseSingleTraversalHUpdate",
	      &LREM_GPU::setUseSingleTraversalHUpdate,
	      "use_single_traversal_h_update"_a);
	c.def("getUseSingleTraversalHUpdate",
	      &LREM_GPU::getUseSingleTraversalHUpdate);
	c.def("setUseStoredHProjections", &LREM_GPU::setUseStoredHProjections,
	      "use_stored_h_projections"_a);
	c.def("getUseStoredHProjections", &LREM_GPU::getUseStoredHProjections);
	c.def("setStoredHProjectionsMaxEvents",
	      &LREM_GPU::setStoredHProjectionsMaxEvents, "max_events"_a);
	c.def("getStoredHProjectionsMaxEvents",
	      &LREM_GPU::getStoredHProjectionsMaxEvents);
	c.def("getLastHPhaseUsedStoredProjections",
	      &LREM_GPU::getLastHPhaseUsedStoredProjections);
	c.def("getLastHPhaseNumChunks", &LREM_GPU::getLastHPhaseNumChunks);
	c.def("getLastHPhaseNumPartialFrames",
	      &LREM_GPU::getLastHPhaseNumPartialFrames);
}
}  // namespace yrt
#endif

namespace yrt
{

LREM_GPU::LREM_GPU(const Scanner& pr_scanner) : OSEM_GPU(pr_scanner), LREM()
{
	std::cout << "Using Low-Rank approximation..." << std::endl;
	projectorParams.updaterType = UpdaterType::LR;
}

void LREM_GPU::prepareBuffersForRecon()
{
	OSEM_GPU::prepareBuffersForRecon();

	const bool dualUpdate = isDualUpdate();

	// Check LR Updater
	ProjectorUpdaterDeviceWrapper* lr = &m_updaterContainer;

	// YN: Check with YD
	// TODO: HBasis should already be set at creation of
	//  OperatorProjectorDevice (in the updater wrapper, in
	//  initUpdater). We can do it again here just in case (if code
	//  changes in wrapper or updater), or trust we will remember to do
	//  it here again if not initialized during projector creation
	std::cout << "Setting HBasis for ProjectorUpdaterDeviceLR..."
			  << std::endl;
	lr->setHBasis(projectorParams.HBasis);
	if (lr->getUpdateH() != projectorParams.updateH)
	{
		throw std::logic_error(
			"member updateH of ProjectorUpdaterLR is "
			"different than input updateH in projectorParams");
	}
	mp_HNumerator->fill(0.f);
	lr->setHBasisWrite(*mp_HNumerator);

	// HBasis is rank x T
	const std::array<size_t, 2> dims = projectorParams.HBasis.getDims();
	const auto rank = static_cast<int>(dims[0]);
	m_cWUpdate.resize(rank, 0.f);
	m_cHUpdate.resize(rank, 0.f);
	m_hPhasePsfApplied = false;

	// Frame durations used by the H-update kernels
	ASSERT_MSG(m_frameDurations.size() == dims[1],
	           "The number of frames in HBasis does not match the number of "
	           "dynamic frames in the input data");
	m_frameDurationsDevice.allocate(m_frameDurations.size(),
	                                {getMainStream(), true});
	m_frameDurationsDevice.copyFromHost(m_frameDurations.data(),
	                                    m_frameDurations.size(),
	                                    {getMainStream(), true});

	if (dualUpdate)
	{
		generateWUpdateSensScaling();
		sync_cWUpdateHostToDevice();
		// TODO: This is suboptimal as the HUpdateSensScaling could be done
		//  on GPU
		generateHUpdateSensScalingInternal();
	}
	else if (projectorParams.updateH)
	{
		prepareHUpdatePhase(1.0f);
	}
	else
	{
		prepareWUpdatePhase();
	}
}

void LREM_GPU::resetEMUpdateImage()
{
	// In H-update mode (without dual update), the EM update image buffer is
	//  not used, no need to reset it
	if (!projectorParams.updateH || isDualUpdate())
	{
		OSEM_GPU::resetEMUpdateImage();
	}

	if (isLowRank() && projectorParams.updateH)
	{
		mp_HNumerator->fill(0.f);
		syncHostToDeviceHBasisWrite();
	}
}

void LREM_GPU::computeEMUpdateImage()
{
	if (projectorParams.updateH && !isDualUpdate())
	{
		// W does not change during the H-update phase. If there is an
		//  image-space PSF, it was already applied to W once in
		//  prepareHUpdatePhase (the MLEM image buffer holds P*W), and the
		//  backward PSF is not needed since only H is accumulated
		if (canUseSingleTraversalHUpdate())
		{
			computeHNumeratorForCurrentSubset();
		}
		else
		{
			computeEMUpdateImageForCurrentSubset();
		}
		return;
	}
	OSEM_GPU::computeEMUpdateImage();
}

void LREM_GPU::applyImageUpdate()
{
	const bool dualUpdate = isDualUpdate();

	if (!projectorParams.updateH || dualUpdate)
	{
		mpd_mlemImage->updateEMThresholdDynamic(mpd_tmpImage1.get(),
		                                        mpd_sensImageBuffer.get(),
		                                        m_cWUpdate, EPS_FLT);
	}
	if (projectorParams.updateH ||
	    (dualUpdate && getCurrentMLEMIteration() > 0))
	{
		// TODO: This is suboptimal as the update could be done on GPU
		//  instead of copying to Device to do it (YN: Did you mean Host ?)
		syncDeviceToHostHBasisWrite();
		applyHUpdate();
		syncHostToDeviceHBasis();
	}
}

void LREM_GPU::completeSubset()
{
	if (isDualUpdate())
	{
		std::cout << "\nUpdating LR Sensitivity image scaling..." << std::endl;

		// Sync with Device side values
		sync_cWUpdateDeviceToHost();

		resetSensScaling();
		generateWUpdateSensScaling();
		generateHUpdateSensScalingInternal();

		// Sync back new Host side values to device
		sync_cWUpdateHostToDevice();
	}
}

void LREM_GPU::endRecon()
{
	// Make sure the MLEM image buffer holds W (and not P*W)
	leaveHUpdatePhase();
	OSEM_GPU::endRecon();
}

void LREM_GPU::setupForDynamicRecon()
{
	OSEM_GPU::setupForDynamicRecon();

	const bool lowRank = isLowRank();
	const bool dualUpdate = isDualUpdate();

	if (dualUpdate)
	{
		projectorParams.updateH = true;
	}

	if (lowRank)
	{
		const Array2DAlias<float> HBasis = projectorParams.HBasis;
		ASSERT_MSG(HBasis.isMemoryValid(),
				   "The H matrix is not defined. Impossible to do Low-Rank "
				   "reconstruction.");

		const std::array<size_t, 2> dims = HBasis.getDims();
		const auto rank = static_cast<int>(dims[0]);

		allocateHBasisTmpBuffer();

		// Ensure that the image parameters used to allocate the
		//  reconstruction image(s) use the rank as the fourth dimension
		//  (instead of the number of dynamic frames)
		imageParams.nt = rank;
	}
}

void LREM_GPU::saveForCurrentIteration()
{
	const int numDigitsInFilename = util::numberOfDigits(num_MLEM_iterations);
	const bool dualUpdate = isDualUpdate();

	if (dualUpdate || !projectorParams.updateH)
	{
		OSEM::saveForCurrentIteration();
	}
	if (dualUpdate || projectorParams.updateH)
	{
		saveHBasisBinary(saveIterPath, getCurrentMLEMIteration() + 1,
		                 numDigitsInFilename);
	}
}

std::unique_ptr<Image> LREM_GPU::reconstructAlternating(
    int numWIterations, int numHSubsets, int numHIterations, int numWSubsets,
    int hStartIteration, int hUpdateInterval, const std::string& out_fname)
{
	numWSubsets = resolveNumWSubsets(numWSubsets, num_OSEM_subsets);
	checkAlternatingReconArgs(numWIterations, numHSubsets, numHIterations,
	                          numWSubsets, hStartIteration, hUpdateInterval,
	                          num_MLEM_iterations);
	ASSERT_MSG(getDataInput() != nullptr, "Data input unspecified");
	ASSERT_MSG(usingListModeInput,
	           "Alternating reconstruction is only supported in List-Mode");

	// The frame bin ranges are computed again for this input data
	m_frameBinRanges.clear();
	m_frameBinRangesComputed = false;
	m_frameBinRangesValid = false;

	// These are restored at the end
	const int originalNumOSEMSubsets = num_OSEM_subsets;
	const bool originalUpdateH = projectorParams.updateH;

	// Initialize in W-update mode, with the W subsets. The sensitivity image
	//  is therefore scaled for the W subsets
	num_OSEM_subsets = numWSubsets;
	projectorParams.updateH = false;
	checkReadyForRecon();
	initializeForRecon();

	// The sensitivity image is scaled by 1/numWSubsets. For the H updates, the
	//  scaling is corrected through the H sensitivity scaling factor
	const float hSensScale =
	    static_cast<float>(numWSubsets) / static_cast<float>(numHSubsets);
	const int numDigitsInFilename = util::numberOfDigits(num_MLEM_iterations);

	// The W-update phase has to be prepared again only after an H-update
	//  phase. For the first iteration, initializeForRecon already prepared it
	bool needWPhasePrep = false;

	for (int iter = 0; iter < num_MLEM_iterations; iter++)
	{
		setCurrentMLEMIteration(iter);
		std::cout << "Alternating iteration " << iter + 1 << "/"
		          << num_MLEM_iterations << "..." << std::endl;

		// W-update phase
		if (needWPhasePrep)
		{
			setNumSubsetsForPhase(numWSubsets);
			prepareWUpdatePhase();
			needWPhasePrep = false;
		}
		for (int wIter = 0; wIter < numWIterations; wIter++)
		{
			std::cout << "W-update iteration " << wIter + 1 << "/"
			          << numWIterations << "..." << std::endl;
			iterate();
			completeMLEMIteration();
		}

		// H-update phase, on the scheduled outer iterations only
		if (isHUpdateIteration(iter, hStartIteration, hUpdateInterval))
		{
			setNumSubsetsForPhase(numHSubsets);
			prepareHUpdatePhase(hSensScale);
			if (!runHPhaseWithStoredProjections(numHIterations))
			{
				for (int hIter = 0; hIter < numHIterations; hIter++)
				{
					std::cout << "H-update iteration " << hIter + 1 << "/"
					          << numHIterations << "..." << std::endl;
					iterate();
					completeMLEMIteration();
				}
			}
			leaveHUpdatePhase();
			needWPhasePrep = true;
		}
		else
		{
			std::cout << "H-update skipped (H schedule)" << std::endl;
		}

		if (saveIterRanges.isIn(iter + 1))
		{
			// Save W (bypasses the updateH-dependent logic of
			//  LREM_GPU::saveForCurrentIteration) and H
			OSEM::saveForCurrentIteration();
			saveHBasisBinary(saveIterPath, iter + 1, numDigitsInFilename);
		}
	}

	std::unique_ptr<Image> outW = finalizeRecon(out_fname);

	num_OSEM_subsets = originalNumOSEMSubsets;
	projectorParams.updateH = originalUpdateH;

	return outW;
}

void LREM_GPU::prepareWUpdatePhase()
{
	projectorParams.updateH = false;
	m_updaterContainer.setUpdateH(false);

	// H may have changed since the last W-update phase
	generateWUpdateSensScaling();
	sync_cWUpdateHostToDevice();
}

void LREM_GPU::prepareHUpdatePhase(float sensScale)
{
	projectorParams.updateH = true;
	m_updaterContainer.setUpdateH(true);

	// Reset H numerator
	mp_HNumerator->fill(0.f);
	m_updaterContainer.setHBasisWrite(*mp_HNumerator);

	if (canUseSingleTraversalHUpdate())
	{
		std::cout << "H-update: single-traversal path" << std::endl;
	}
	else
	{
		std::cout << "H-update: projector updater path" << std::endl;
	}

	// W may have changed since the last H-update phase. This has to be
	//  computed with W itself (not P*W)
	ASSERT(!m_hPhasePsfApplied);
	generateHUpdateSensScalingInternal();
	for (float& cH_r : m_cHUpdate)
	{
		cH_r *= sensScale;
	}

	// W does not change during the H-update phase, so the image-space PSF is
	//  applied only once. After the swap, "mlemImage" holds P*W and "tmpImage2"
	//  holds W
	if (flagImagePSF)
	{
		ASSERT(mpd_tmpImage2 != nullptr);
		mpd_tmpImage2->fill(0.0);
		imagePsf->applyA(mpd_mlemImage.get(), mpd_tmpImage2.get());
		mpd_mlemImage.swap(mpd_tmpImage2);
		m_hPhasePsfApplied = true;
	}
}

void LREM_GPU::leaveHUpdatePhase()
{
	if (m_hPhasePsfApplied)
	{
		// Put W back in the "mlemImage" buffer
		mpd_mlemImage.swap(mpd_tmpImage2);
		m_hPhasePsfApplied = false;
	}
}

void LREM_GPU::setUseSingleTraversalHUpdate(bool p_useSingleTraversalHUpdate)
{
	m_useSingleTraversalHUpdate = p_useSingleTraversalHUpdate;
}

bool LREM_GPU::getUseSingleTraversalHUpdate() const
{
	return m_useSingleTraversalHUpdate;
}

void LREM_GPU::setUseStoredHProjections(bool p_useStoredHProjections)
{
	m_useStoredHProjections = p_useStoredHProjections;
}

bool LREM_GPU::getUseStoredHProjections() const
{
	return m_useStoredHProjections;
}

void LREM_GPU::setStoredHProjectionsMaxEvents(long long p_maxEvents)
{
	m_storedHProjectionsMaxEvents = p_maxEvents;
}

long long LREM_GPU::getStoredHProjectionsMaxEvents() const
{
	return m_storedHProjectionsMaxEvents;
}

bool LREM_GPU::getLastHPhaseUsedStoredProjections() const
{
	return m_lastHPhaseUsedStoredProjections;
}

size_t LREM_GPU::getLastHPhaseNumChunks() const
{
	return m_lastHPhaseNumChunks;
}

size_t LREM_GPU::getLastHPhaseNumPartialFrames() const
{
	return m_lastHPhaseNumPartialFrames;
}

bool LREM_GPU::canUseSingleTraversalHUpdate()
{
	if (!m_useSingleTraversalHUpdate || isDualUpdate())
	{
		return false;
	}

	// YD: Only the Siddon projector has the rank accumulation for now. The DD
	//  projector (and its projection-space PSF) still use the updater path
	if (projectorParams.projectorType != ProjectorType::SIDDON)
	{
		return false;
	}

	const auto rank = projectorParams.HBasis.getDims()[0];
	return rank > 0 &&
	       rank <= static_cast<size_t>(
	                   ProjectorUpdaterDeviceLR::MaxRankForHAccumulation);
}

void LREM_GPU::computeHNumeratorForCurrentSubset()
{
	const int currentSubset = getCurrentOSEMSubset();
	const int numBatchesInCurrentSubset = getNumBatchesInSubset(currentSubset);

	const cudaStream_t* mainStream = getMainStream();

	for (int batch = 0; batch < numBatchesInCurrentSubset; batch++)
	{
		std::cout << "Batch " << batch + 1 << "/" << numBatchesInCurrentSubset
		          << "..." << std::endl;

		precomputeBatchPropsForRecon(currentSubset, batch);
		loadPrecomputedBatchPropsToDevice(currentSubset, batch,
		                                  {mainStream, true});

		computeHNumeratorForLoadedBatch(getBatchSize(currentSubset, batch),
		                                {mainStream, false});
	}

	if (mainStream != nullptr)
	{
		cudaStreamSynchronize(*mainStream);
	}
}

void LREM_GPU::computeHNumeratorForLoadedBatch(size_t p_batchSize,
                                               GPULaunchConfig launchConfig)
{
	const size_t batchSize = p_batchSize;
	const GPULaunchParams launchParams =
	    util::initiateDeviceParameters(batchSize);

	const ProjectionData* dataInput = getDataInput();
	ASSERT(dataInput != nullptr);

	// The MLEM image buffer holds W (or P*W if there is an image-space PSF)
	auto inputImageForForwardProj_ptr =
	    dynamic_cast<ImageDevice*>(getMLEMImageBuffer());
	ASSERT(inputImageForForwardProj_ptr != nullptr);
	ASSERT(inputImageForForwardProj_ptr->isMemoryValid());
	const RawImage inputImageForForwardProj =
		getRawImage(*inputImageForForwardProj_ptr);

	// HBasis is rank x T
	const std::array<size_t, 2> dims = projectorParams.HBasis.getDims();
	const auto rank = static_cast<int>(dims[0]);
	const auto numDynamicFrames = static_cast<int>(dims[1]);
	ASSERT(rank <= ProjectorUpdaterDeviceLR::MaxRankForHAccumulation);
	ASSERT_MSG(inputImageForForwardProj_ptr->getParams().nt ==
	               static_cast<ssize_t>(rank),
	           "The MLEM image must have one frame per rank");

	const float* pd_HBasis = m_updaterContainer.getHBasisDevicePointer();
	double* pd_HNumerator = m_updaterContainer.getHBasisWriteDevicePointer();

	const float globalScaleFactor = mp_corrector->getGlobalScalingFactor();
	const float measurementUniformValue = dataInput->getProjectionValue(0);

	const ProjectionPropertyManager* pd_projPropManager =
	    mpd_propStruct->getManagerDevicePointer();
	const PropertyUnit* pd_projectionProperties =
	    mpd_propStruct->getDevicePointer();

	const TimeOfFlightHelper* pd_tofHelper = nullptr;
	if (mp_tofHelper != nullptr)
	{
		pd_tofHelper = mp_tofHelper->getDevicePointer();
	}

	const RawScannerParams scannerParams = getRawScannerParams(scanner);
	const int numRays = projectorParams.numRays;

	if (launchConfig.stream != nullptr)
	{
		computeHNumeratorLR_kernel<<<launchParams.gridSize,
		                             launchParams.blockSize, 0,
		                             *launchConfig.stream>>>(
		    inputImageForForwardProj, pd_HBasis, pd_HNumerator, rank,
		    numDynamicFrames, globalScaleFactor, measurementUniformValue,
		    m_frameDurationsDevice.getDevicePointer(), pd_projPropManager,
		    pd_projectionProperties, pd_tofHelper,
		    scannerParams, numRays, denomThreshold, batchSize);
	}
	else
	{
		computeHNumeratorLR_kernel<<<launchParams.gridSize,
		                             launchParams.blockSize>>>(
		    inputImageForForwardProj, pd_HBasis, pd_HNumerator, rank,
		    numDynamicFrames, globalScaleFactor, measurementUniformValue,
		    m_frameDurationsDevice.getDevicePointer(), pd_projPropManager,
		    pd_projectionProperties, pd_tofHelper,
		    scannerParams, numRays, denomThreshold, batchSize);
	}

	synchronizeIfNeeded(launchConfig);
	ASSERT(cudaCheckError());
}

bool LREM_GPU::computeFrameBinRanges(
    std::vector<FrameBinRange>& pr_ranges) const
{
	const ProjectionData* dataInput = getDataInput();
	ASSERT(dataInput != nullptr);

	const size_t numBins = dataInput->count();
	const size_t numDynamicFrames = projectorParams.HBasis.getDims()[1];
	const bool hasDynamicFraming = dataInput->hasDynamicFraming();

	pr_ranges.assign(numDynamicFrames, FrameBinRange{0ull, 0ull, 0ull});
	if (numBins == 0)
	{
		return true;
	}

	// A run of consecutive (valid) events of the same frame
	struct FrameRun
	{
		frame_t frame;
		bin_t first;
		bin_t last;
		size_t count;
	};

	// Contiguous blocks of bins, each one scanned serially. Events outside of
	//  the framing (negative frame) are ignored
	const int numThreads = globals::getNumThreads();
	const size_t numBlocks =
	    std::min(numBins, static_cast<size_t>(std::max(numThreads, 1)) * 4);
	const size_t blockSize = (numBins + numBlocks - 1) / numBlocks;
	std::vector<std::vector<FrameRun>> blockRuns(numBlocks);
	std::vector<char> blockIsValid(numBlocks, 1);

	util::parallelForChunked(
	    numBlocks, numThreads,
	    [&blockRuns, &blockIsValid, dataInput, numBins, blockSize,
	     numDynamicFrames, hasDynamicFraming](size_t block, int /*tid*/)
	    {
		    std::vector<FrameRun>& runs = blockRuns[block];
		    const bin_t binBegin = block * blockSize;
		    const bin_t binEnd = std::min(numBins, binBegin + blockSize);
		    for (bin_t bin = binBegin; bin < binEnd; bin++)
		    {
			    // Same frame as the one given to the projection properties
			    const frame_t frame =
			        hasDynamicFraming ? dataInput->getDynamicFrame(bin) : 0;
			    if (frame < 0)
			    {
				    continue;
			    }
			    if (static_cast<size_t>(frame) >= numDynamicFrames ||
			        (!runs.empty() && frame < runs.back().frame))
			    {
				    blockIsValid[block] = 0;
				    return;
			    }
			    if (runs.empty() || frame != runs.back().frame)
			    {
				    runs.push_back(FrameRun{frame, bin, bin, 1ull});
			    }
			    else
			    {
				    runs.back().last = bin;
				    runs.back().count++;
			    }
		    }
	    });

	// Merge the runs of all the blocks
	frame_t lastFrame = -1;
	for (size_t block = 0; block < numBlocks; block++)
	{
		if (!blockIsValid[block])
		{
			return false;
		}
		for (const FrameRun& run : blockRuns[block])
		{
			FrameBinRange& range = pr_ranges[run.frame];
			if (run.frame == lastFrame)
			{
				range.last = run.last;
				range.count += run.count;
			}
			else if (run.frame > lastFrame)
			{
				range = FrameBinRange{run.first, run.last, run.count};
				lastFrame = run.frame;
			}
			else
			{
				return false;
			}
		}
	}
	return true;
}

std::vector<LREM_GPU::HPhaseChunk>
    LREM_GPU::planHPhaseChunks(const std::vector<FrameBinRange>& pr_ranges,
                               size_t p_capacity)
{
	std::vector<HPhaseChunk> chunks;
	const auto numFrames = static_cast<frame_t>(pr_ranges.size());

	HPhaseChunk current{0, 0, 0ull, 0ull, 0ull};
	bool currentHasEvents = false;

	for (frame_t t = 0; t < numFrames; t++)
	{
		const FrameBinRange& range = pr_ranges[t];
		if (range.count == 0)
		{
			// Empty frames are still updated (to zero), with the current chunk
			current.frameEnd = t + 1;
			continue;
		}

		if (currentHasEvents && range.last + 1 - current.binBegin > p_capacity)
		{
			// The frame does not fit in the current chunk: start a new one
			chunks.push_back(current);
			current = HPhaseChunk{t, t, 0ull, 0ull, 0ull};
			currentHasEvents = false;
		}

		if (!currentHasEvents)
		{
			current.binBegin = range.first;
			currentHasEvents = true;
		}
		current.frameEnd = t + 1;
		current.binEnd = range.last + 1;

		if (current.binEnd - current.binBegin > p_capacity)
		{
			// YD: Frame larger than the store (alone in its chunk): only its
			//  first events are stored, the others are re-traversed for every
			//  subset. The frame is never split across H updates
			current.binStoredEnd = current.binBegin + p_capacity;
			chunks.push_back(current);
			current = HPhaseChunk{t + 1, t + 1, 0ull, 0ull, 0ull};
			currentHasEvents = false;
		}
		else
		{
			current.binStoredEnd = current.binEnd;
		}
	}
	if (current.frameEnd > current.frameBegin || chunks.empty())
	{
		chunks.push_back(current);
	}
	return chunks;
}

size_t LREM_GPU::getStoredHProjectionRecordSize() const
{
	const auto rank = projectorParams.HBasis.getDims()[0];
	const ProjectionPropertyManager& propManager =
	    mp_binLoader->getPropertyManager();

	// Projections, additive term and frame
	size_t recordSize = rank * sizeof(float) + sizeof(float) + sizeof(frame_t);
	if (propManager.has(ProjectionPropertyType::MEASUREMENT))
	{
		recordSize += sizeof(float);
	}
	if (propManager.has(ProjectionPropertyType::ATTENUATION_PRECORRECTION))
	{
		recordSize += sizeof(float);
	}
	return recordSize;
}

bool LREM_GPU::allocateStoredHProjections(size_t p_capacity)
{
	const auto rank = projectorParams.HBasis.getDims()[0];
	const ProjectionPropertyManager& propManager =
	    mp_binLoader->getPropertyManager();
	const GPULaunchConfig launchConfig{getMainStream(), true};

	m_storedHProjectionsCapacity = p_capacity;
	if (p_capacity == 0)
	{
		return true;
	}

	try
	{
		m_storedHProjectionsDevice.allocate(rank * p_capacity, launchConfig);
		m_storedAdditiveDevice.allocate(p_capacity, launchConfig);
		m_storedFramesDevice.allocate(p_capacity, launchConfig);
		if (propManager.has(ProjectionPropertyType::MEASUREMENT))
		{
			m_storedMeasurementsDevice.allocate(p_capacity, launchConfig);
		}
		if (propManager.has(ProjectionPropertyType::ATTENUATION_PRECORRECTION))
		{
			m_storedPrecorrectionsDevice.allocate(p_capacity, launchConfig);
		}
	}
	catch (const std::exception& e)
	{
		std::cout << "Could not allocate the device store of H projections ("
		          << e.what() << ")" << std::endl;
		deallocateStoredHProjections();
		return false;
	}
	return true;
}

void LREM_GPU::deallocateStoredHProjections()
{
	const GPULaunchConfig launchConfig{getMainStream(), true};
	m_storedHProjectionsDevice.deallocate(launchConfig);
	m_storedAdditiveDevice.deallocate(launchConfig);
	m_storedFramesDevice.deallocate(launchConfig);
	m_storedMeasurementsDevice.deallocate(launchConfig);
	m_storedPrecorrectionsDevice.deallocate(launchConfig);
	m_storedSubsetOffsetsDevice.deallocate(launchConfig);
	m_storedHProjectionsCapacity = 0ull;
}

bool LREM_GPU::runHPhaseWithStoredProjections(int p_numHIterations)
{
	m_lastHPhaseUsedStoredProjections = false;
	m_lastHPhaseNumChunks = 0ull;
	m_lastHPhaseNumPartialFrames = 0ull;

	if (!m_useStoredHProjections || !canUseSingleTraversalHUpdate())
	{
		return false;
	}
	ASSERT(projectorParams.updateH);
	ASSERT(usingListModeInput);

	if (!m_frameBinRangesComputed)
	{
		std::cout << "Computing the event ranges of the dynamic frames..."
		          << std::endl;
		m_frameBinRangesValid = computeFrameBinRanges(m_frameBinRanges);
		m_frameBinRangesComputed = true;
	}
	if (!m_frameBinRangesValid)
	{
		std::cout << "H-update: stored H projections not used (the dynamic "
		             "frames are not in increasing, non-overlapping event "
		             "ranges)"
		          << std::endl;
		return false;
	}

	// HBasis is rank x T
	const std::array<size_t, 2> dims = projectorParams.HBasis.getDims();
	const auto rank = static_cast<int>(dims[0]);
	const auto numDynamicFrames = static_cast<int>(dims[1]);

	// Number of bins between the first and last framed events
	bin_t firstFramedBin = 0ull;
	bin_t lastFramedBin = 0ull;
	bool hasFramedEvents = false;
	for (const FrameBinRange& range : m_frameBinRanges)
	{
		if (range.count > 0)
		{
			if (!hasFramedEvents)
			{
				firstFramedBin = range.first;
				hasFramedEvents = true;
			}
			lastFramedBin = range.last;
		}
	}
	const size_t numFramedBins =
	    hasFramedEvents ? lastFramedBin - firstFramedBin + 1 : 0ull;

	const cudaStream_t* mainStream = getMainStream();

	// YD: Memory. The store of H projections first uses the free device
	//  memory. If that is not enough, the EM update image (not used in the
	//  H-update phase) is freed and the device batch buffer (sized for the
	//  largest batch) is re-allocated smaller. Both are restored at the end of
	//  the phase. The host batch buffer keeps its size
	const size_t originalBatchSize = m_allocatedBatchSize;
	const size_t propsElementSize =
	    mp_binLoader->getProjectionPropertiesElementSize();
	const size_t recordSize = getStoredHProjectionRecordSize();
	const bool capacityIsForced = m_storedHProjectionsMaxEvents >= 0;
	size_t neededCapacity = numFramedBins;
	if (capacityIsForced)
	{
		neededCapacity = std::min(
		    neededCapacity, static_cast<size_t>(m_storedHProjectionsMaxEvents));
	}

	m_storedHBatchSize = originalBatchSize;
	bool buffersShrunk = false;
	size_t capacity = getMemAvailable(DefaultMemoryShare) / recordSize;
	if (capacity < neededCapacity)
	{
		mpd_tmpImage1 = nullptr;
		mpd_propStruct = nullptr;
		cudaDeviceSynchronize();
		buffersShrunk = true;

		const size_t memAvailable = getMemAvailable(DefaultMemoryShare);
		const size_t threadsPerBlock = globals::ThreadsPerBlockData;
		size_t batchSize =
		    static_cast<size_t>(static_cast<float>(memAvailable) *
		                        StoredHProjectionsBatchMemoryShare) /
		    (threadsPerBlock * propsElementSize) * threadsPerBlock;
		batchSize = std::max(std::min(batchSize, originalBatchSize),
		                     std::min(threadsPerBlock, originalBatchSize));
		m_storedHBatchSize = batchSize;
		allocateDeviceBatchBuffer(m_storedHBatchSize);

		const size_t batchBytes = batchSize * propsElementSize;
		capacity = memAvailable > batchBytes ?
		               (memAvailable - batchBytes) / recordSize :
		               0ull;
	}
	capacity = std::min(capacity, neededCapacity);

	// Restore the buffers of the regular path
	auto restoreBuffers = [this, buffersShrunk, originalBatchSize, mainStream]()
	{
		if (buffersShrunk)
		{
			allocateDeviceBatchBuffer(originalBatchSize);
			mpd_tmpImage1 = std::make_unique<ImageDeviceOwned>(
			    getImageParams(), mainStream);
			mpd_tmpImage1->allocate(false);
		}
	};

	bool useStore = true;
	if (!capacityIsForced &&
	    capacity < std::min(MinStoredHProjectionsEvents, numFramedBins))
	{
		std::cout << "H-update: stored H projections not used (not enough "
		             "device memory)"
		          << std::endl;
		useStore = false;
	}
	if (useStore && !allocateStoredHProjections(capacity))
	{
		std::cout << "H-update: stored H projections not used" << std::endl;
		useStore = false;
	}
	if (!useStore)
	{
		restoreBuffers();
		return false;
	}

	// Frame-aligned chunks
	const std::vector<HPhaseChunk> chunks =
	    planHPhaseChunks(m_frameBinRanges, capacity);
	size_t numPartialFrames = 0ull;
	for (size_t c = 0; c < chunks.size(); c++)
	{
		const HPhaseChunk& chunk = chunks[c];
		// The chunks must tile all the frames
		ASSERT(chunk.frameBegin == (c == 0 ? 0 : chunks[c - 1].frameEnd));
		ASSERT(chunk.binBegin <= chunk.binStoredEnd &&
		       chunk.binStoredEnd <= chunk.binEnd);
		ASSERT(chunk.binStoredEnd - chunk.binBegin <= capacity);
		for (frame_t t = chunk.frameBegin; t < chunk.frameEnd; t++)
		{
			const FrameBinRange& range = m_frameBinRanges[t];
			ASSERT(range.count == 0 || (range.first >= chunk.binBegin &&
			                            range.last < chunk.binEnd));
		}
		if (chunk.binStoredEnd < chunk.binEnd)
		{
			numPartialFrames++;
		}
	}
	ASSERT(chunks.back().frameEnd == numDynamicFrames);

	std::cout << "H-update: stored H projections (" << capacity
	          << " events of " << recordSize << " bytes in the store, "
	          << chunks.size() << " chunk(s), " << numPartialFrames
	          << " partially stored frame(s))" << std::endl;

	// H stays on the device for the whole phase
	syncHostToDeviceHBasis();
	double* pd_HNumerator = m_updaterContainer.getHBasisWriteDevicePointer();
	const size_t HNumeratorBytes =
	    sizeof(double) * static_cast<size_t>(rank) * numDynamicFrames;
	if (mainStream != nullptr)
	{
		cudaMemsetAsync(pd_HNumerator, 0, HNumeratorBytes, *mainStream);
	}
	else
	{
		cudaMemset(pd_HNumerator, 0, HNumeratorBytes);
	}

	// Inverse of the H sensitivity, as in LREM::applyHUpdate
	std::vector<float> cHInv(rank);
	for (int r = 0; r < rank; r++)
	{
		cHInv[r] = 1.0f / std::max(m_cHUpdate[r], EPS_FLT);
	}
	m_cHUpdateDevice.allocate(rank, {mainStream, true});
	m_cHUpdateDevice.copyFromHost(cHInv.data(), rank, {mainStream, true});

	for (size_t c = 0; c < chunks.size(); c++)
	{
		const HPhaseChunk& chunk = chunks[c];
		std::cout << "H-update chunk " << c + 1 << "/" << chunks.size()
		          << " (frames " << chunk.frameBegin << " to "
		          << chunk.frameEnd - 1 << ", "
		          << chunk.binStoredEnd - chunk.binBegin << " stored and "
		          << chunk.binEnd - chunk.binStoredEnd
		          << " re-traversed events)..." << std::endl;

		computeStoredSubsetOffsets(chunk);
		storeHProjectionsForChunk(chunk);

		for (int hIter = 0; hIter < p_numHIterations; hIter++)
		{
			for (int subsetId = 0; subsetId < num_OSEM_subsets; subsetId++)
			{
				sweepStoredHProjectionsForChunk(chunk, subsetId);
				traverseNonStoredBinsForChunk(chunk, subsetId);
				updateHColumnsForChunk(chunk);
			}
		}
	}

	if (mainStream != nullptr)
	{
		cudaStreamSynchronize(*mainStream);
	}
	ASSERT(cudaCheckError());
	syncDeviceToHostHBasis();

	deallocateStoredHProjections();
	restoreBuffers();

	m_lastHPhaseUsedStoredProjections = true;
	m_lastHPhaseNumChunks = chunks.size();
	m_lastHPhaseNumPartialFrames = numPartialFrames;
	return true;
}

void LREM_GPU::computeStoredSubsetOffsets(const HPhaseChunk& pr_chunk)
{
	const auto numSubsets = static_cast<bin_t>(num_OSEM_subsets);
	const bin_t binBegin = pr_chunk.binBegin;
	const bin_t binEnd = pr_chunk.binStoredEnd;

	m_storedSubsetOffsets.assign(numSubsets + 1, 0ull);
	for (bin_t subsetId = 0; subsetId < numSubsets; subsetId++)
	{
		// First bin of the subset in the chunk (bin % numSubsets == subsetId)
		const bin_t firstBin =
		    binBegin + (subsetId + numSubsets - binBegin % numSubsets) %
		                   numSubsets;
		const size_t numBinsInSubset =
		    firstBin < binEnd ? (binEnd - 1 - firstBin) / numSubsets + 1 : 0;
		m_storedSubsetOffsets[subsetId + 1] =
		    m_storedSubsetOffsets[subsetId] + numBinsInSubset;
	}
	ASSERT(m_storedSubsetOffsets[numSubsets] == binEnd - binBegin);

	const GPULaunchConfig launchConfig{getMainStream(), true};
	m_storedSubsetOffsetsDevice.allocate(numSubsets + 1, launchConfig);
	m_storedSubsetOffsetsDevice.copyFromHost(m_storedSubsetOffsets.data(),
	                                         numSubsets + 1, launchConfig);
}

void LREM_GPU::storeHProjectionsForChunk(const HPhaseChunk& pr_chunk)
{
	const size_t numStoredBins = pr_chunk.binStoredEnd - pr_chunk.binBegin;
	if (numStoredBins == 0)
	{
		return;
	}

	const cudaStream_t* mainStream = getMainStream();

	// The MLEM image buffer holds W (or P*W if there is an image-space PSF)
	auto inputImageForForwardProj_ptr =
	    dynamic_cast<ImageDevice*>(getMLEMImageBuffer());
	ASSERT(inputImageForForwardProj_ptr != nullptr);
	ASSERT(inputImageForForwardProj_ptr->isMemoryValid());
	const RawImage inputImageForForwardProj =
	    getRawImage(*inputImageForForwardProj_ptr);

	const auto rank = static_cast<int>(projectorParams.HBasis.getDims()[0]);
	const float globalScaleFactor = mp_corrector->getGlobalScalingFactor();
	const TimeOfFlightHelper* pd_tofHelper = nullptr;
	if (mp_tofHelper != nullptr)
	{
		pd_tofHelper = mp_tofHelper->getDevicePointer();
	}
	const RawScannerParams scannerParams = getRawScannerParams(scanner);
	const int numRays = projectorParams.numRays;

	const BinIteratorRange binIter(pr_chunk.binBegin,
	                               pr_chunk.binStoredEnd - 1, 1);
	ASSERT(binIter.size() == numStoredBins);

	for (size_t offset = 0; offset < numStoredBins;
	     offset += m_storedHBatchSize)
	{
		const size_t batchSize =
		    std::min(m_storedHBatchSize, numStoredBins - offset);
		precomputeBatchPropsForRecon(&binIter, offset, batchSize);
		loadPrecomputedBatchPropsToDevice(batchSize, {mainStream, true});

		const GPULaunchParams launchParams =
		    util::initiateDeviceParameters(batchSize);
		const ProjectionPropertyManager* pd_projPropManager =
		    mpd_propStruct->getManagerDevicePointer();
		const PropertyUnit* pd_projectionProperties =
		    mpd_propStruct->getDevicePointer();
		const bin_t batchFirstBin = pr_chunk.binBegin + offset;

		if (mainStream != nullptr)
		{
			storeHProjectionsLR_kernel<<<launchParams.gridSize,
			                             launchParams.blockSize, 0,
			                             *mainStream>>>(
			    inputImageForForwardProj, rank, globalScaleFactor,
			    pd_projPropManager, pd_projectionProperties, pd_tofHelper,
			    scannerParams, numRays, batchSize, batchFirstBin,
			    pr_chunk.binBegin, num_OSEM_subsets,
			    m_storedSubsetOffsetsDevice.getDevicePointer(),
			    pr_chunk.frameBegin, pr_chunk.frameEnd,
			    m_storedHProjectionsCapacity,
			    m_storedHProjectionsDevice.getDevicePointer(),
			    m_storedAdditiveDevice.getDevicePointer(),
			    m_storedFramesDevice.getDevicePointer(),
			    m_storedMeasurementsDevice.getDevicePointer(),
			    m_storedPrecorrectionsDevice.getDevicePointer());
		}
		else
		{
			storeHProjectionsLR_kernel<<<launchParams.gridSize,
			                             launchParams.blockSize>>>(
			    inputImageForForwardProj, rank, globalScaleFactor,
			    pd_projPropManager, pd_projectionProperties, pd_tofHelper,
			    scannerParams, numRays, batchSize, batchFirstBin,
			    pr_chunk.binBegin, num_OSEM_subsets,
			    m_storedSubsetOffsetsDevice.getDevicePointer(),
			    pr_chunk.frameBegin, pr_chunk.frameEnd,
			    m_storedHProjectionsCapacity,
			    m_storedHProjectionsDevice.getDevicePointer(),
			    m_storedAdditiveDevice.getDevicePointer(),
			    m_storedFramesDevice.getDevicePointer(),
			    m_storedMeasurementsDevice.getDevicePointer(),
			    m_storedPrecorrectionsDevice.getDevicePointer());
		}
		ASSERT(cudaCheckError());
	}
}

void LREM_GPU::sweepStoredHProjectionsForChunk(const HPhaseChunk& pr_chunk,
                                               int p_subsetId)
{
	const size_t firstSlot = m_storedSubsetOffsets[p_subsetId];
	const size_t numSlots = m_storedSubsetOffsets[p_subsetId + 1] - firstSlot;
	if (numSlots == 0)
	{
		return;
	}
	ASSERT(firstSlot + numSlots <= pr_chunk.binStoredEnd - pr_chunk.binBegin);

	const std::array<size_t, 2> dims = projectorParams.HBasis.getDims();
	const auto rank = static_cast<int>(dims[0]);
	const auto numDynamicFrames = static_cast<int>(dims[1]);
	const float measurementUniformValue = getDataInput()->getProjectionValue(0);

	const float* pd_HBasis = m_updaterContainer.getHBasisDevicePointer();
	double* pd_HNumerator = m_updaterContainer.getHBasisWriteDevicePointer();

	const GPULaunchParams launchParams =
	    util::initiateDeviceParameters(numSlots);
	const cudaStream_t* mainStream = getMainStream();

	if (mainStream != nullptr)
	{
		sweepStoredHProjectionsLR_kernel<<<launchParams.gridSize,
		                                   launchParams.blockSize, 0,
		                                   *mainStream>>>(
		    pd_HBasis, pd_HNumerator, rank, numDynamicFrames,
		    measurementUniformValue,
		    m_frameDurationsDevice.getDevicePointer(), denomThreshold,
		    m_storedHProjectionsCapacity, firstSlot, numSlots,
		    m_storedHProjectionsDevice.getDevicePointer(),
		    m_storedAdditiveDevice.getDevicePointer(),
		    m_storedFramesDevice.getDevicePointer(),
		    m_storedMeasurementsDevice.getDevicePointer(),
		    m_storedPrecorrectionsDevice.getDevicePointer());
	}
	else
	{
		sweepStoredHProjectionsLR_kernel<<<launchParams.gridSize,
		                                   launchParams.blockSize>>>(
		    pd_HBasis, pd_HNumerator, rank, numDynamicFrames,
		    measurementUniformValue,
		    m_frameDurationsDevice.getDevicePointer(), denomThreshold,
		    m_storedHProjectionsCapacity, firstSlot, numSlots,
		    m_storedHProjectionsDevice.getDevicePointer(),
		    m_storedAdditiveDevice.getDevicePointer(),
		    m_storedFramesDevice.getDevicePointer(),
		    m_storedMeasurementsDevice.getDevicePointer(),
		    m_storedPrecorrectionsDevice.getDevicePointer());
	}
	ASSERT(cudaCheckError());
}

void LREM_GPU::traverseNonStoredBinsForChunk(const HPhaseChunk& pr_chunk,
                                             int p_subsetId)
{
	if (pr_chunk.binStoredEnd >= pr_chunk.binEnd)
	{
		return;
	}

	// Bins of the subset in [binStoredEnd, binEnd[
	const auto numSubsets = static_cast<bin_t>(num_OSEM_subsets);
	const auto subsetId = static_cast<bin_t>(p_subsetId);
	const bin_t binBegin = pr_chunk.binStoredEnd;
	const bin_t firstBin =
	    binBegin +
	    (subsetId + numSubsets - binBegin % numSubsets) % numSubsets;
	if (firstBin >= pr_chunk.binEnd)
	{
		return;
	}
	const BinIteratorRange binIter(firstBin, pr_chunk.binEnd - 1, numSubsets);
	const size_t numBins = binIter.size();

	const cudaStream_t* mainStream = getMainStream();
	for (size_t offset = 0; offset < numBins; offset += m_storedHBatchSize)
	{
		const size_t batchSize =
		    std::min(m_storedHBatchSize, numBins - offset);
		precomputeBatchPropsForRecon(&binIter, offset, batchSize);
		loadPrecomputedBatchPropsToDevice(batchSize, {mainStream, true});
		computeHNumeratorForLoadedBatch(batchSize, {mainStream, false});
	}
}

void LREM_GPU::updateHColumnsForChunk(const HPhaseChunk& pr_chunk)
{
	const size_t numFramesInChunk = pr_chunk.frameEnd - pr_chunk.frameBegin;
	if (numFramesInChunk == 0)
	{
		return;
	}

	const std::array<size_t, 2> dims = projectorParams.HBasis.getDims();
	const auto rank = static_cast<int>(dims[0]);
	const auto numDynamicFrames = static_cast<int>(dims[1]);

	float* pd_HBasis = m_updaterContainer.getHBasisDevicePointer();
	double* pd_HNumerator = m_updaterContainer.getHBasisWriteDevicePointer();

	const GPULaunchParams launchParams =
	    util::initiateDeviceParameters(numFramesInChunk * rank);
	const cudaStream_t* mainStream = getMainStream();

	if (mainStream != nullptr)
	{
		updateHColumnsLR_kernel<<<launchParams.gridSize, launchParams.blockSize,
		                          0, *mainStream>>>(
		    pd_HBasis, pd_HNumerator, m_cHUpdateDevice.getDevicePointer(),
		    rank, numDynamicFrames, pr_chunk.frameBegin, pr_chunk.frameEnd);
	}
	else
	{
		updateHColumnsLR_kernel<<<launchParams.gridSize,
		                          launchParams.blockSize>>>(
		    pd_HBasis, pd_HNumerator, m_cHUpdateDevice.getDevicePointer(),
		    rank, numDynamicFrames, pr_chunk.frameBegin, pr_chunk.frameEnd);
	}
	ASSERT(cudaCheckError());
}

ProjectorParams& LREM_GPU::getProjectorParams()
{
	return projectorParams;
}
ImageBase* LREM_GPU::getEMUpdateImageBuffer()
{
	// Usual case
	if (!projectorParams.updateH || isDualUpdate())
	{
		return OSEM_GPU::getEMUpdateImageBuffer();
	}
	// When updating H, destImage must be the actual image (and not
	//  a zeroed buffer) to retrieve the value from the image during
	//  backupdate
	return mpd_mlemImage.get();
}

void LREM_GPU::setupProjectorUpdater(const ProjectorParams& params)
{
	if (params.updaterType == UpdaterType::LR)
	{
		if (params.HBasis.getSizeTotal() == 0)
		{
			throw std::invalid_argument(
			    "LR updater was requested but HBasis is empty");
		}

		m_updaterContainer.initUpdater(params.updaterType, params.HBasis,
		                               params.updateH);
	}
	else if (params.updaterType == UpdaterType::LRDUALUPDATE)
	{
		if (params.HBasis.getSizeTotal() == 0)
		{
			throw std::invalid_argument(
			    "LRDUALUPDATE updater was requested but HBasis is empty");
		}
		throw std::invalid_argument(
		    "LRDUALUPDATE updater is not implemented on GPU yet");
	}
	else
	{
		// For updaters requiring no arguments
		OSEM_GPU::setupProjectorUpdater(params);
	}
}

void LREM_GPU::generateHUpdateSensScalingInternal()
{
	const ImageDevice* W_imgDevice = mpd_mlemImage.get();
	ASSERT(W_imgDevice != nullptr);

	// copy to host
	auto W_img = std::make_unique<ImageOwned>(W_imgDevice->getParams());
	W_img->allocate();
	W_imgDevice->transferToHostMemory(W_img.get(), true);

	if (usingListModeInput)
	{
		// In List-Mode, the device sensitivity image is a copy of the host
		//  one, no need to transfer it back
		const Image* s_img = getSensitivityImage(0);
		ASSERT(s_img != nullptr);
		generateHUpdateSensScaling(*W_img, *s_img);
	}
	else
	{
		const ImageDevice* s_imgDevice = mpd_sensImageBuffer.get();
		ASSERT(s_imgDevice != nullptr);

		// copy to host
		auto s_img = std::make_unique<ImageOwned>(s_imgDevice->getParams());
		s_img->allocate();
		s_imgDevice->transferToHostMemory(s_img.get(), true);

		generateHUpdateSensScaling(*W_img, *s_img);
	}
}

void LREM_GPU::sync_cWUpdateDeviceToHost()
{
	if (m_cWUpdateDevice.isAllocated())
	{
		const GPULaunchConfig launchConfig{nullptr, true};
		m_cWUpdateDevice.copyToHost(m_cWUpdate.data(), m_cWUpdate.size(),
		                            launchConfig);
	}
	else
	{
		throw std::logic_error("m_cWUpdateDevice is not allocated");
	}
}

void LREM_GPU::sync_cWUpdateHostToDevice()
{
	const GPULaunchConfig launchConfig{nullptr, true};
	if (!m_cWUpdateDevice.isAllocated())
	{
		m_cWUpdateDevice.allocate(m_cWUpdate.size(), launchConfig);
	}
	m_cWUpdateDevice.copyFromHost(m_cWUpdate.data(), m_cWUpdate.size(),
	                              launchConfig);
}

void LREM_GPU::syncHostToDeviceHBasis()
{
	m_updaterContainer.syncHostToDeviceHBasis();
}

void LREM_GPU::syncDeviceToHostHBasis()
{
	m_updaterContainer.syncDeviceToHostHBasis();
}

void LREM_GPU::syncHostToDeviceHBasisWrite()
{
	m_updaterContainer.syncHostToDeviceHBasisWrite();
}

void LREM_GPU::syncDeviceToHostHBasisWrite()
{
	m_updaterContainer.syncDeviceToHostHBasisWrite();
}

// Warp-level reductions below assume complete warps
static_assert(globals::ThreadsPerBlockData % 32 == 0,
              "The block size must be a multiple of the warp size");

// Gather the LOR (and detector orientation, TOF) of the event "eventId" of the
//  loaded batch and forward project it, keeping the per-rank projections in
//  pp_rankAccum. Returns the forward value sum_j a_j sum_r H[r] W'[r][j]
//  (before correction factors). The gathering mirrors
//  computeEMUpdateImage_kernel (OSEM_GPU.cu)
__device__ __forceinline__ float projectEventWithRankAccumulation(
    const RawImage& pr_forwImage,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    const TimeOfFlightHelper* pd_tofHelper,
    const RawScannerParams& pr_scannerParams, int p_numRays, long p_eventId,
    frame_t p_eventFrame, const float* pp_hValues, float* pp_rankAccum,
    int p_rank)
{
	// Gather LOR
	const float* lor = pd_projPropManager->getDataPtr<float>(
	    pd_projectionProperties, p_eventId, ProjectionPropertyType::LOR);
	static_assert(sizeof(Line3D) == sizeof(float3) * 2);
	float3 p1{lor[0], lor[1], lor[2]};
	float3 p2{lor[3], lor[4], lor[5]};

	// Subtract image offset
	p1.x -= pr_forwImage.rawParams.off_x;
	p1.y -= pr_forwImage.rawParams.off_y;
	p1.z -= pr_forwImage.rawParams.off_z;
	p2.x -= pr_forwImage.rawParams.off_x;
	p2.y -= pr_forwImage.rawParams.off_y;
	p2.z -= pr_forwImage.rawParams.off_z;

	// Gather detector orientation if available
	float3 n1 = {};
	float3 n2 = {};
	if (pd_projPropManager->has(ProjectionPropertyType::DET_ORIENT))
	{
		const float* detOrient = pd_projPropManager->getDataPtr<float>(
		    pd_projectionProperties, p_eventId,
		    ProjectionPropertyType::DET_ORIENT);
		n1 = {detOrient[0], detOrient[1], detOrient[2]};
		n2 = {detOrient[3], detOrient[4], detOrient[5]};
	}

	// Gather TOF
	float tofValue = 0;
	const bool hasTOF = pd_projPropManager->has(ProjectionPropertyType::TOF);
	if (hasTOF)
	{
		tofValue = pd_projPropManager->getDataValue<float>(
		    pd_projectionProperties, p_eventId, ProjectionPropertyType::TOF);
	}

	float update = 0.0f;
	if (hasTOF)
	{
		if (p_numRays == 1)
		{
			projectSiddon<true, true, true, false, false, true>(
			    update, pr_forwImage.rawPointer, nullptr, p1, p2, n1, n2,
			    p_eventFrame, pd_tofHelper, tofValue, pr_scannerParams,
			    pr_forwImage.rawParams, p_numRays, p_eventId, pp_hValues,
			    pp_rankAccum, p_rank);
		}
		else
		{
			projectSiddon<true, true, true, true, false, true>(
			    update, pr_forwImage.rawPointer, nullptr, p1, p2, n1, n2,
			    p_eventFrame, pd_tofHelper, tofValue, pr_scannerParams,
			    pr_forwImage.rawParams, p_numRays, p_eventId, pp_hValues,
			    pp_rankAccum, p_rank);
		}
	}
	else
	{
		if (p_numRays == 1)
		{
			projectSiddon<true, false, true, false, false, true>(
			    update, pr_forwImage.rawPointer, nullptr, p1, p2, n1, n2,
			    p_eventFrame, pd_tofHelper, tofValue, pr_scannerParams,
			    pr_forwImage.rawParams, p_numRays, p_eventId, pp_hValues,
			    pp_rankAccum, p_rank);
		}
		else
		{
			projectSiddon<true, false, true, true, false, true>(
			    update, pr_forwImage.rawPointer, nullptr, p1, p2, n1, n2,
			    p_eventFrame, pd_tofHelper, tofValue, pr_scannerParams,
			    pr_forwImage.rawParams, p_numRays, p_eventId, pp_hValues,
			    pp_rankAccum, p_rank);
		}
	}
	return update;
}

// Sum of "p_value" over the lanes of "p_groupMask". All the lanes of the group
//  must call this function with the same mask. Every lane of the group gets the
//  sum
__device__ inline double warpGroupSum(double p_value, unsigned int p_groupMask)
{
	constexpr unsigned int FullWarpMask = 0xffffffffu;
	if (p_groupMask == FullWarpMask)
	{
		// Common case: the whole warp shares the same frame
#pragma unroll
		for (int offset = 16; offset > 0; offset /= 2)
		{
			p_value += __shfl_xor_sync(FullWarpMask, p_value, offset);
		}
		return p_value;
	}

	double sum = 0.0;
	unsigned int remaining = p_groupMask;
	while (remaining != 0u)
	{
		const int srcLane = __ffs(remaining) - 1;
		sum += __shfl_sync(p_groupMask, p_value, srcLane);
		remaining &= remaining - 1u;
	}
	return sum;
}

// H_num[r][frame] += ratio * values[r], reduced over the lanes of the warp that
//  contribute to the same frame, then one (double) atomic add per rank and per
//  group of lanes. Every lane of the warp must call this function
__device__ __forceinline__ void accumulateHNumeratorWarp(
    bool p_contributes, frame_t p_frame, float p_ratio, const float* pp_values,
    int p_rank, int p_numDynamicFrames, double* pd_HNumerator)
{
	constexpr int MaxRank = ProjectorUpdaterDeviceLR::MaxRankForHAccumulation;
	constexpr unsigned int FullWarpMask = 0xffffffffu;

	const unsigned int contributingMask =
	    __ballot_sync(FullWarpMask, p_contributes);
	if (p_contributes)
	{
		const unsigned int frameMask =
		    __match_any_sync(contributingMask, p_frame);
		const int laneId = static_cast<int>(threadIdx.x % 32);
		const int leaderLane = __ffs(frameMask) - 1;
		const double ratioDouble = static_cast<double>(p_ratio);
		double* HNumerator_ptr = pd_HNumerator + p_frame;

#pragma unroll
		for (int r = 0; r < MaxRank; ++r)
		{
			if (r < p_rank)
			{
				const double contribution =
				    ratioDouble * static_cast<double>(pp_values[r]);
				const double sum = warpGroupSum(contribution, frameMask);
				if (laneId == leaderLane)
				{
					atomicAdd(HNumerator_ptr +
					              static_cast<size_t>(r) * p_numDynamicFrames,
					          sum);
				}
			}
		}
	}
}

__global__ void computeHNumeratorLR_kernel(
    RawImage forwImage, const float* pd_HBasis, double* pd_HNumerator,
    int rank, int numDynamicFrames, float globalScaleFactor,
    float measurementUniformValue, const float* pd_frameDurations,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    const TimeOfFlightHelper* pd_tofHelper, RawScannerParams scannerParams,
    int numRays, float denomThreshold, size_t batchSize)
{
	constexpr int MaxRank = ProjectorUpdaterDeviceLR::MaxRankForHAccumulation;

	const long eventId = blockIdx.x * blockDim.x + threadIdx.x;

	// Per-rank forward projections c_r of the event
	float rankAccum[MaxRank];
#pragma unroll
	for (int r = 0; r < MaxRank; ++r)
	{
		rankAccum[r] = 0.0f;
	}
	float ratio = 0.0f;
	frame_t dynamicFrame = -1;
	bool contributes = false;

	// YD: No early return in this kernel: every lane of the warp has to reach
	//  the warp-level reduction below
	if (eventId < batchSize)
	{
		// The gathering of properties and corrections mirrors
		//  computeEMUpdateImage_kernel (OSEM_GPU.cu)
		const bool hasMeasurement =  // Non-uniform measurements
		    pd_projPropManager->has(ProjectionPropertyType::MEASUREMENT);
		const bool hasSensitivityFactor =
		    pd_projPropManager->has(ProjectionPropertyType::SENSITIVITY);
		const bool hasAttenuationFactor =
		    pd_projPropManager->has(ProjectionPropertyType::ATTENUATION);
		const bool hasRandomsEstimate =
		    pd_projPropManager->has(ProjectionPropertyType::RANDOMS_ESTIMATE);
		const bool hasScatterEstimate =
		    pd_projPropManager->has(ProjectionPropertyType::SCATTER_ESTIMATE);
		const bool hasAttenuationPrecorrectionFactor = pd_projPropManager->has(
		    ProjectionPropertyType::ATTENUATION_PRECORRECTION);

		// Gather measurement
		float measurement = measurementUniformValue;
		if (hasMeasurement)
		{
			measurement = pd_projPropManager->getDataValue<float>(
			    pd_projectionProperties, eventId,
			    ProjectionPropertyType::MEASUREMENT);
		}

		// Gather multiplicative correction factors
		float sensitivity = 1.0f;
		float attenuation = 1.0f;
		if (hasSensitivityFactor)
		{
			sensitivity = pd_projPropManager->getDataValue<float>(
			    pd_projectionProperties, eventId,
			    ProjectionPropertyType::SENSITIVITY);
		}
		if (hasAttenuationFactor)
		{
			attenuation = pd_projPropManager->getDataValue<float>(
			    pd_projectionProperties, eventId,
			    ProjectionPropertyType::ATTENUATION);
		}

		// Gather dynamic frame
		frame_t eventFrame = 0;
		if (pd_projPropManager->has(ProjectionPropertyType::DYNAMIC_FRAME))
		{
			eventFrame = pd_projPropManager->getDataValue<frame_t>(
			    pd_projectionProperties, eventId,
			    ProjectionPropertyType::DYNAMIC_FRAME);
		}

		// If measurement is zero (or its multiplicative factors are zero),
		//  or if the dynamic frame is negative (disabled event), we can skip
		//  the LOR.
		if (measurement != 0.0f && attenuation != 0.0f &&
		    sensitivity != 0.0f && eventFrame >= 0)
		{
			// H column of the event's frame, read once per event
			float hValues[MaxRank];
			const float* H_ptr = pd_HBasis + eventFrame;
#pragma unroll
			for (int r = 0; r < MaxRank; ++r)
			{
				hValues[r] = (r < rank) ? H_ptr[r * numDynamicFrames] : 0.0f;
			}

			// Forward project, keeping the per-rank projections
			float update = projectEventWithRankAccumulation(
			    forwImage, pd_projPropManager, pd_projectionProperties,
			    pd_tofHelper, scannerParams, numRays, eventId, eventFrame,
			    hValues, rankAccum, rank);

			// Apply correction factors
			update *= globalScaleFactor;
			update *= sensitivity;
			update *= attenuation;
			if (hasRandomsEstimate)
			{
				update += pd_projPropManager->getDataValue<float>(
				    pd_projectionProperties, eventId,
				    ProjectionPropertyType::RANDOMS_ESTIMATE);
			}
			if (hasScatterEstimate)
			{
				update += pd_projPropManager->getDataValue<float>(
				    pd_projectionProperties, eventId,
				    ProjectionPropertyType::SCATTER_ESTIMATE);
			}

			// Multiply by the frame duration
			update *= pd_frameDurations[eventFrame];

			if (hasAttenuationPrecorrectionFactor)
			{
				update *= pd_projPropManager->getDataValue<float>(
				    pd_projectionProperties, eventId,
				    ProjectionPropertyType::ATTENUATION_PRECORRECTION);
			}

			// to prevent numerical instability
			if (fabsf(update) > denomThreshold)
			{
				// Divide measurements
				update = measurement / update;

				// Apply multiplicative correction factors for the backward
				update *= globalScaleFactor;
				update *= sensitivity;
				update *= attenuation;

				// Instead of backprojecting "update" (which would add
				//  update * a_j * W'[r][j] to H_num[r][t] for every voxel j),
				//  add update * c_r once
				ratio = update;
				dynamicFrame = eventFrame;
				contributes = true;
			}
		}
	}

	// Warp-level reduction over the lanes that contribute to the same frame,
	//  then one atomic add per rank and per group of lanes
	accumulateHNumeratorWarp(contributes, dynamicFrame, ratio, rankAccum, rank,
	                         numDynamicFrames, pd_HNumerator);
}

__global__ void storeHProjectionsLR_kernel(
    RawImage forwImage, int rank, float globalScaleFactor,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    const TimeOfFlightHelper* pd_tofHelper, RawScannerParams scannerParams,
    int numRays, size_t batchSize, bin_t batchFirstBin, bin_t chunkFirstBin,
    int numSubsets, const size_t* pd_subsetOffsets, frame_t chunkFrameBegin,
    frame_t chunkFrameEnd, size_t capacity, float* pd_storedProjections,
    float* pd_storedAdditive, frame_t* pd_storedFrames,
    float* pd_storedMeasurements, float* pd_storedPrecorrections)
{
	constexpr int MaxRank = ProjectorUpdaterDeviceLR::MaxRankForHAccumulation;

	const long eventId = blockIdx.x * blockDim.x + threadIdx.x;
	if (eventId >= batchSize)
	{
		return;
	}

	// Position in the store: the events are grouped by subset, and sorted by
	//  bin inside a subset
	const bin_t bin = batchFirstBin + static_cast<bin_t>(eventId);
	const auto numSubsetsBin = static_cast<bin_t>(numSubsets);
	const bin_t subsetId = bin % numSubsetsBin;
	const bin_t firstBinOfSubset =
	    chunkFirstBin +
	    (subsetId + numSubsetsBin - chunkFirstBin % numSubsetsBin) %
	        numSubsetsBin;
	const size_t slot = pd_subsetOffsets[subsetId] +
	                    (bin - firstBinOfSubset) / numSubsetsBin;

	// The gathering of properties mirrors computeHNumeratorLR_kernel
	const bool hasMeasurement =  // Non-uniform measurements
	    pd_projPropManager->has(ProjectionPropertyType::MEASUREMENT);
	const bool hasSensitivityFactor =
	    pd_projPropManager->has(ProjectionPropertyType::SENSITIVITY);
	const bool hasAttenuationFactor =
	    pd_projPropManager->has(ProjectionPropertyType::ATTENUATION);
	const bool hasRandomsEstimate =
	    pd_projPropManager->has(ProjectionPropertyType::RANDOMS_ESTIMATE);
	const bool hasScatterEstimate =
	    pd_projPropManager->has(ProjectionPropertyType::SCATTER_ESTIMATE);
	const bool hasAttenuationPrecorrectionFactor = pd_projPropManager->has(
	    ProjectionPropertyType::ATTENUATION_PRECORRECTION);

	// Measurement (only stored if non-uniform). If uniform, the measurement
	//  value is given to the sweep kernel. A zero measurement skips the event
	bool skipEvent = false;
	if (hasMeasurement)
	{
		const float measurement = pd_projPropManager->getDataValue<float>(
		    pd_projectionProperties, eventId,
		    ProjectionPropertyType::MEASUREMENT);
		pd_storedMeasurements[slot] = measurement;
		skipEvent = (measurement == 0.0f);
	}

	float sensitivity = 1.0f;
	float attenuation = 1.0f;
	if (hasSensitivityFactor)
	{
		sensitivity = pd_projPropManager->getDataValue<float>(
		    pd_projectionProperties, eventId,
		    ProjectionPropertyType::SENSITIVITY);
	}
	if (hasAttenuationFactor)
	{
		attenuation = pd_projPropManager->getDataValue<float>(
		    pd_projectionProperties, eventId,
		    ProjectionPropertyType::ATTENUATION);
	}

	frame_t eventFrame = 0;
	if (pd_projPropManager->has(ProjectionPropertyType::DYNAMIC_FRAME))
	{
		eventFrame = pd_projPropManager->getDataValue<frame_t>(
		    pd_projectionProperties, eventId,
		    ProjectionPropertyType::DYNAMIC_FRAME);
	}

	// Additive term
	float additive = 0.0f;
	if (hasRandomsEstimate)
	{
		additive += pd_projPropManager->getDataValue<float>(
		    pd_projectionProperties, eventId,
		    ProjectionPropertyType::RANDOMS_ESTIMATE);
	}
	if (hasScatterEstimate)
	{
		additive += pd_projPropManager->getDataValue<float>(
		    pd_projectionProperties, eventId,
		    ProjectionPropertyType::SCATTER_ESTIMATE);
	}
	pd_storedAdditive[slot] = additive;

	if (hasAttenuationPrecorrectionFactor)
	{
		pd_storedPrecorrections[slot] = pd_projPropManager->getDataValue<float>(
		    pd_projectionProperties, eventId,
		    ProjectionPropertyType::ATTENUATION_PRECORRECTION);
	}

	// Same skipping conditions as computeHNumeratorLR_kernel. YD: An event
	//  whose frame is outside of the chunk can only be an invalid event (whose
	//  properties are zeroed, with a zero contribution), it is skipped so that
	//  it never contributes to a frame that was already updated
	if (skipEvent || attenuation == 0.0f || sensitivity == 0.0f ||
	    eventFrame < chunkFrameBegin || eventFrame >= chunkFrameEnd)
	{
		pd_storedFrames[slot] = -1;
		return;
	}

	// Per-rank forward projections c_r of the event (the H values are not
	//  needed here)
	float rankAccum[MaxRank];
	float hValues[MaxRank];
#pragma unroll
	for (int r = 0; r < MaxRank; ++r)
	{
		rankAccum[r] = 0.0f;
		hValues[r] = 0.0f;
	}
	projectEventWithRankAccumulation(forwImage, pd_projPropManager,
	                                 pd_projectionProperties, pd_tofHelper,
	                                 scannerParams, numRays, eventId,
	                                 eventFrame, hValues, rankAccum, rank);

	// d_r = c_r * (global scale * sensitivity * attenuation), in the same order
	//  as the correction factors of computeHNumeratorLR_kernel
#pragma unroll
	for (int r = 0; r < MaxRank; ++r)
	{
		if (r < rank)
		{
			float d = rankAccum[r];
			d *= globalScaleFactor;
			d *= sensitivity;
			d *= attenuation;
			pd_storedProjections[static_cast<size_t>(r) * capacity + slot] = d;
		}
	}
	pd_storedFrames[slot] = eventFrame;
}

__global__ void sweepStoredHProjectionsLR_kernel(
    const float* pd_HBasis, double* pd_HNumerator, int rank,
    int numDynamicFrames, float measurementUniformValue,
    const float* pd_frameDurations, float denomThreshold, size_t capacity,
    size_t firstSlot, size_t numSlots,
    const float* pd_storedProjections, const float* pd_storedAdditive,
    const frame_t* pd_storedFrames, const float* pd_storedMeasurements,
    const float* pd_storedPrecorrections)
{
	constexpr int MaxRank = ProjectorUpdaterDeviceLR::MaxRankForHAccumulation;

	const long threadId = blockIdx.x * blockDim.x + threadIdx.x;

	float dValues[MaxRank];
	float ratio = 0.0f;
	frame_t frame = -1;
	bool contributes = false;

	// YD: No early return in this kernel: every lane of the warp has to reach
	//  the warp-level reduction below
	if (threadId < numSlots)
	{
		const size_t slot = firstSlot + static_cast<size_t>(threadId);
		const frame_t storedFrame = pd_storedFrames[slot];
		if (storedFrame >= 0)
		{
			// Forward value q = (sum_r H[r][t] d_r + additive) *
			//  frameDuration[t] * precorrection
			const float* H_ptr = pd_HBasis + storedFrame;
			float forward = 0.0f;
#pragma unroll
			for (int r = 0; r < MaxRank; ++r)
			{
				if (r < rank)
				{
					dValues[r] =
					    pd_storedProjections[static_cast<size_t>(r) * capacity +
					                         slot];
					forward = fmaf(H_ptr[r * numDynamicFrames], dValues[r],
					               forward);
				}
				else
				{
					dValues[r] = 0.0f;
				}
			}
			forward += pd_storedAdditive[slot];
			forward *= pd_frameDurations[storedFrame];
			if (pd_storedPrecorrections != nullptr)
			{
				forward *= pd_storedPrecorrections[slot];
			}

			// to prevent numerical instability
			if (fabsf(forward) > denomThreshold)
			{
				const float measurement = (pd_storedMeasurements != nullptr) ?
				                              pd_storedMeasurements[slot] :
				                              measurementUniformValue;
				ratio = measurement / forward;
				frame = storedFrame;
				contributes = true;
			}
		}
	}

	accumulateHNumeratorWarp(contributes, frame, ratio, dValues, rank,
	                         numDynamicFrames, pd_HNumerator);
}

__global__ void updateHColumnsLR_kernel(float* pd_HBasis,
                                        double* pd_HNumerator,
                                        const float* pd_cHInv, int rank,
                                        int numDynamicFrames,
                                        frame_t frameBegin, frame_t frameEnd)
{
	const long threadId = blockIdx.x * blockDim.x + threadIdx.x;
	const long numFramesInRange = frameEnd - frameBegin;
	if (threadId >= numFramesInRange * rank)
	{
		return;
	}

	const int r = static_cast<int>(threadId / numFramesInRange);
	const frame_t t =
	    frameBegin + static_cast<frame_t>(threadId % numFramesInRange);
	const size_t pos = static_cast<size_t>(r) * numDynamicFrames + t;

	// Same arithmetic as LREM::applyHUpdate (numerator in float, no FMA)
	const float numerator = static_cast<float>(pd_HNumerator[pos]);
	pd_HBasis[pos] =
	    __fmul_rn(pd_HBasis[pos], __fmul_rn(numerator, pd_cHInv[r]));
	pd_HNumerator[pos] = 0.0;
}

}  // namespace yrt
