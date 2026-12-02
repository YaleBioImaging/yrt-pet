/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/LREM_GPU.cuh"

#include "yrt-pet/operators/OperatorProjectorDevice.cuh"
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
		computeEMUpdateImageForCurrentSubset();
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

}  // namespace yrt
