/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/LREM_CPU.hpp"

#include "yrt-pet/operators/OperatorProjector.hpp"
#include "yrt-pet/utils/Tools.hpp"

#if BUILD_PYBIND11
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_lrem_cpu(pybind11::module& m)
{
	auto c = py::class_<LREM_CPU, LREM, OSEM_CPU>(m, "LREM_CPU");
}
}  // namespace yrt
#endif

namespace yrt
{

LREM_CPU::LREM_CPU(const Scanner& pr_scanner) : OSEM_CPU(pr_scanner), LREM()
{
	std::cout << "Using Low-Rank approximation..." << std::endl;
	projectorParams.updaterType = UpdaterType::LR;
}

void LREM_CPU::prepareBuffersForRecon()
{
	OSEM_CPU::prepareBuffersForRecon();

	const bool dualUpdate = isDualUpdate();

	// Check LR Updater
	ProjectorUpdaterLR* lr = getUpdaterLR();
	ASSERT_MSG(lr->getUpdateH() == projectorParams.updateH,
	           "Member updateH of ProjectorUpdaterLR is "
	           "different than input updateH in projectorParams");

	// HBasis shape is [rank, T]
	const std::array<size_t, 2> dims = projectorParams.HBasis.getDims();
	const auto rank = static_cast<int>(dims[0]);
	m_cWUpdate.resize(rank, 0.f);
	m_cHUpdate.resize(rank, 0.f);
	m_hPhasePsfApplied = false;

	if (dualUpdate)
	{
		generateWUpdateSensScaling();

		const Image& sensImage =
		    *dynamic_cast<const Image*>(getSensImageBuffer());
		generateHUpdateSensScaling(*outImage, sensImage);
		mp_HNumerator->fill(0.f);
		std::cout << "Setting HBasis for "
		             "ProjectorUpdaterDeviceLR..."
		          << std::endl;
		lr->setHBasis(projectorParams.HBasis);
		lr->setHBasisWrite(*mp_HNumerator);  // write into mp_HWrite

		lr->setCurrentImgBuffer(outImage.get());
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

void LREM_CPU::resetEMUpdateImage()
{
	// In H-update mode (without dual update), the EM update image buffer is
	//  not used, no need to reset it
	if (!projectorParams.updateH || isDualUpdate())
	{
		OSEM_CPU::resetEMUpdateImage();
	}

	if ((isLowRank() && projectorParams.updateH) || isDualUpdate())
	{
		mp_HNumerator->fill(0.f);
	}
}

void LREM_CPU::computeEMUpdateImage()
{
	if (projectorParams.updateH && !isDualUpdate())
	{
		// W does not change during the H-update phase. If there is an
		//  image-space PSF, it was already applied to W once in
		//  prepareHUpdatePhase (outImage holds P*W), and the backward PSF is
		//  not needed since only H is accumulated
		computeEMUpdateImageForCurrentSubset();
		return;
	}
	OSEM_CPU::computeEMUpdateImage();
}

void LREM_CPU::applyImageUpdate()
{
	// This is because the CPU implementation accumulated the H value for
	//  every thread individually. We therefore need to re-accumulate all the H
	//  matrices of every thread into one matrix
	if (isLowRank())
	{
		ASSERT(mp_projector != nullptr);
		auto updater =
		    dynamic_cast<ProjectorUpdaterLR*>(mp_projector->getUpdater());
		ASSERT(updater != nullptr);
		if (updater->getUpdateH())
		{
			updater->accumulateH();
		}
	}

	const bool dualUpdate = isDualUpdate();

	if (!projectorParams.updateH || dualUpdate)
	{
		outImage->updateEMThresholdDynamic(mp_mlemImageTmpEMRatio.get(),
		                                   getSensImageBuffer(), m_cWUpdate,
		                                   EPS_FLT);
	}
	if (projectorParams.updateH ||
	    (dualUpdate && getCurrentMLEMIteration() > 0))
	{
		applyHUpdate();
	}
}

void LREM_CPU::completeSubset()
{
	if (isDualUpdate())
	{
		std::cout << "\nUpdating LR Sensitivity image scaling..." << std::endl;

		const Image& sensImage =
		    *dynamic_cast<const Image*>(getSensImageBuffer());

		resetSensScaling();
		generateWUpdateSensScaling();
		generateHUpdateSensScaling(*outImage, sensImage);
	}
}

void LREM_CPU::endRecon()
{
	// Make sure outImage holds W (and not P*W)
	leaveHUpdatePhase();
	OSEM_CPU::endRecon();
}

void LREM_CPU::setupForDynamicRecon()
{
	OSEM_CPU::setupForDynamicRecon();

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

void LREM_CPU::saveForCurrentIteration()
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

std::unique_ptr<Image> LREM_CPU::reconstructAlternating(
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
			//  LREM_CPU::saveForCurrentIteration) and H
			OSEM::saveForCurrentIteration();
			saveHBasisBinary(saveIterPath, iter + 1, numDigitsInFilename);
		}
	}

	std::unique_ptr<Image> outW = finalizeRecon(out_fname);

	num_OSEM_subsets = originalNumOSEMSubsets;
	projectorParams.updateH = originalUpdateH;

	return outW;
}

void LREM_CPU::prepareWUpdatePhase()
{
	projectorParams.updateH = false;
	getUpdaterLR()->setUpdateH(false);

	// H may have changed since the last W-update phase
	generateWUpdateSensScaling();
}

void LREM_CPU::prepareHUpdatePhase(float sensScale)
{
	ProjectorUpdaterLR* lr = getUpdaterLR();

	projectorParams.updateH = true;
	lr->setUpdateH(true);

	// W may have changed since the last H-update phase. This has to be
	//  computed with W itself (not P*W)
	ASSERT(!m_hPhasePsfApplied);
	const Image& sensImage = *dynamic_cast<const Image*>(getSensImageBuffer());
	generateHUpdateSensScaling(*outImage, sensImage);
	for (float& cH_r : m_cHUpdate)
	{
		cH_r *= sensScale;
	}

	// Reset H numerator
	mp_HNumerator->fill(0.f);
	std::cout << "Setting HBasis for ProjectorUpdaterLR..." << std::endl;
	lr->setHBasis(projectorParams.HBasis);
	lr->setHBasisWrite(*mp_HNumerator);  // write into mp_HWrite
	lr->setCurrentImgBuffer(outImage.get());

	// W does not change during the H-update phase, so the image-space PSF is
	//  applied only once. After the swap, "outImage" holds P*W and
	//  "imageTmpPsf" holds W
	if (flagImagePSF)
	{
		ASSERT(mp_imageTmpPsf != nullptr);
		mp_imageTmpPsf->fill(0.0);
		imagePsf->applyA(outImage.get(), mp_imageTmpPsf.get());
		outImage.swap(mp_imageTmpPsf);
		m_hPhasePsfApplied = true;
	}
}

void LREM_CPU::leaveHUpdatePhase()
{
	if (m_hPhasePsfApplied)
	{
		// Put W back in the "outImage" buffer
		outImage.swap(mp_imageTmpPsf);
		m_hPhasePsfApplied = false;
	}
}

ProjectorUpdaterLR* LREM_CPU::getUpdaterLR() const
{
	Projector* proj = mp_projector.get();
	ASSERT_MSG(proj != nullptr, "Projector undefined");
	auto* lr = dynamic_cast<ProjectorUpdaterLR*>(proj->getUpdater());
	ASSERT_MSG(lr != nullptr, "proj->getUpdater could not be cast "
	                          "to ProjectorUpdaterLR");
	return lr;
}

ProjectorParams& LREM_CPU::getProjectorParams()
{
	return projectorParams;
}

ImageBase* LREM_CPU::getEMUpdateImageBuffer()
{
	if (!projectorParams.updateH || isDualUpdate())
	{
		// Normal situation
		return OSEM_CPU::getEMUpdateImageBuffer();
	}
	// When updating H, destImage must be the actual image (and not
	//  a zeroed buffer) to retrieve the value from the image during
	//  backupdate
	return outImage.get();
}

}  // namespace yrt
