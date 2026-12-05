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
			for (int hIter = 0; hIter < numHIterations; hIter++)
			{
				std::cout << "H-update iteration " << hIter + 1 << "/"
				          << numHIterations << "..." << std::endl;
				iterate();
				completeMLEMIteration();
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

		computeHNumeratorForLoadedBatch(currentSubset, batch,
		                                {mainStream, false});
	}

	if (mainStream != nullptr)
	{
		cudaStreamSynchronize(*mainStream);
	}
}

void LREM_GPU::computeHNumeratorForLoadedBatch(int subsetId, int batchId,
                                               GPULaunchConfig launchConfig)
{
	const size_t batchSize = getBatchSize(subsetId, batchId);
	const GPULaunchParams launchParams =
	    util::initiateDeviceParameters(batchSize);

	const ProjectionData* dataInput = getDataInput();
	ASSERT(dataInput != nullptr);

	// The MLEM image buffer holds W (or P*W if there is an image-space PSF)
	auto inputImageForForwardProj_ptr =
	    dynamic_cast<ImageDevice*>(getMLEMImageBuffer());
	ASSERT(inputImageForForwardProj_ptr != nullptr);
	ASSERT(inputImageForForwardProj_ptr->isMemoryValid());
	const CUImage inputImageForForwardProj =
	    DeviceSynchronized::getCUImage(*inputImageForForwardProj_ptr);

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

	const CUScannerParams scannerParams =
	    DeviceSynchronized::getCUScannerParams(scanner);
	const int numRays = projectorParams.numRays;

	if (launchConfig.stream != nullptr)
	{
		computeHNumeratorLR_kernel<<<launchParams.gridSize,
		                             launchParams.blockSize, 0,
		                             *launchConfig.stream>>>(
		    inputImageForForwardProj, pd_HBasis, pd_HNumerator, rank,
		    numDynamicFrames, globalScaleFactor, measurementUniformValue,
		    pd_projPropManager, pd_projectionProperties, pd_tofHelper,
		    scannerParams, numRays, denomThreshold, batchSize);
	}
	else
	{
		computeHNumeratorLR_kernel<<<launchParams.gridSize,
		                             launchParams.blockSize>>>(
		    inputImageForForwardProj, pd_HBasis, pd_HNumerator, rank,
		    numDynamicFrames, globalScaleFactor, measurementUniformValue,
		    pd_projPropManager, pd_projectionProperties, pd_tofHelper,
		    scannerParams, numRays, denomThreshold, batchSize);
	}

	synchronizeIfNeeded(launchConfig);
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

__global__ void computeHNumeratorLR_kernel(
    CUImage forwImage, const float* pd_HBasis, double* pd_HNumerator,
    int rank, int numDynamicFrames, float globalScaleFactor,
    float measurementUniformValue,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    const TimeOfFlightHelper* pd_tofHelper, CUScannerParams scannerParams,
    int numRays, float denomThreshold, size_t batchSize)
{
	constexpr int MaxRank = ProjectorUpdaterDeviceLR::MaxRankForHAccumulation;
	constexpr unsigned int FullWarpMask = 0xffffffffu;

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
			// Gather LOR
			const float* lor = pd_projPropManager->getDataPtr<float>(
			    pd_projectionProperties, eventId, ProjectionPropertyType::LOR);
			static_assert(sizeof(Line3D) == sizeof(float3) * 2);
			float3 p1{lor[0], lor[1], lor[2]};
			float3 p2{lor[3], lor[4], lor[5]};

			// Subtract image offset
			p1.x -= forwImage.params.off_x;
			p1.y -= forwImage.params.off_y;
			p1.z -= forwImage.params.off_z;
			p2.x -= forwImage.params.off_x;
			p2.y -= forwImage.params.off_y;
			p2.z -= forwImage.params.off_z;

			// Gather detector orientation if available
			float3 n1 = {};
			float3 n2 = {};
			if (pd_projPropManager->has(ProjectionPropertyType::DET_ORIENT))
			{
				const float* detOrient = pd_projPropManager->getDataPtr<float>(
				    pd_projectionProperties, eventId,
				    ProjectionPropertyType::DET_ORIENT);
				n1 = {detOrient[0], detOrient[1], detOrient[2]};
				n2 = {detOrient[3], detOrient[4], detOrient[5]};
			}

			// Gather TOF
			float tofValue = 0;
			const bool hasTOF =
			    pd_projPropManager->has(ProjectionPropertyType::TOF);
			if (hasTOF)
			{
				tofValue = pd_projPropManager->getDataValue<float>(
				    pd_projectionProperties, eventId,
				    ProjectionPropertyType::TOF);
			}

			// H column of the event's frame, read once per event
			float hValues[MaxRank];
			const float* H_ptr = pd_HBasis + eventFrame;
#pragma unroll
			for (int r = 0; r < MaxRank; ++r)
			{
				hValues[r] = (r < rank) ? H_ptr[r * numDynamicFrames] : 0.0f;
			}

			// Forward project, keeping the per-rank projections
			float update = 0.0f;
			if (hasTOF)
			{
				if (numRays == 1)
				{
					projectSiddon<true, true, true, false, false, true>(
					    update, forwImage.devicePointer, nullptr, p1, p2, n1,
					    n2, eventFrame, pd_tofHelper, tofValue, scannerParams,
					    forwImage.params, numRays, eventId, hValues,
					    rankAccum, rank);
				}
				else
				{
					projectSiddon<true, true, true, true, false, true>(
					    update, forwImage.devicePointer, nullptr, p1, p2, n1,
					    n2, eventFrame, pd_tofHelper, tofValue, scannerParams,
					    forwImage.params, numRays, eventId, hValues,
					    rankAccum, rank);
				}
			}
			else
			{
				if (numRays == 1)
				{
					projectSiddon<true, false, true, false, false, true>(
					    update, forwImage.devicePointer, nullptr, p1, p2, n1,
					    n2, eventFrame, pd_tofHelper, tofValue, scannerParams,
					    forwImage.params, numRays, eventId, hValues,
					    rankAccum, rank);
				}
				else
				{
					projectSiddon<true, false, true, true, false, true>(
					    update, forwImage.devicePointer, nullptr, p1, p2, n1,
					    n2, eventFrame, pd_tofHelper, tofValue, scannerParams,
					    forwImage.params, numRays, eventId, hValues,
					    rankAccum, rank);
				}
			}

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
	const unsigned int contributingMask =
	    __ballot_sync(FullWarpMask, contributes);
	if (contributes)
	{
		const unsigned int frameMask =
		    __match_any_sync(contributingMask, dynamicFrame);
		const int laneId = static_cast<int>(threadIdx.x % 32);
		const int leaderLane = __ffs(frameMask) - 1;
		const double ratioDouble = static_cast<double>(ratio);
		double* HNumerator_ptr = pd_HNumerator + dynamicFrame;

#pragma unroll
		for (int r = 0; r < MaxRank; ++r)
		{
			if (r < rank)
			{
				const double contribution =
				    ratioDouble * static_cast<double>(rankAccum[r]);
				const double sum = warpGroupSum(contribution, frameMask);
				if (laneId == leaderLane)
				{
					atomicAdd(HNumerator_ptr +
					              static_cast<size_t>(r) * numDynamicFrames,
					          sum);
				}
			}
		}
	}
}

}  // namespace yrt
