/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/operators/ProjectorParams.hpp"
#include "yrt-pet/utils/Array.hpp"

namespace yrt
{
class LREM
{
public:
	// YN: Should this class be "friend" with OSEM ?

	LREM() = default;
	virtual ~LREM() = default;

	bool isLowRank();
	bool isDualUpdate();
	void setUpdateH(bool updateH);
	void setHBasis(const Array2DBase<float>& HBasis);
	void saveHBasisBinary(const std::string& base_path, int iter,
	                      int numDigitsInFilename);

	// Alternating W/H reconstruction in a single call (List-Mode only).
	//  Every outer iteration (num_MLEM_iterations of them) does:
	//   - numWIterations iterations of W updates with numWSubsets subsets
	//   - numHIterations iterations of H updates with numHSubsets subsets,
	//     only on the outer iterations given by the H schedule below
	//  If numWSubsets is negative, num_OSEM_subsets is used.
	//  H schedule (outer iterations numbered from 1, as printed and saved):
	//   H is updated on outer iteration k if k >= hStartIteration and
	//   (k - hStartIteration) is a multiple of hUpdateInterval. With
	//   hStartIteration = hUpdateInterval = 1, H is updated every time.
	//  H is updated in place (in the bound HBasis), W is returned.
	virtual std::unique_ptr<Image>
	    reconstructAlternating(int numWIterations, int numHSubsets,
	                           int numHIterations, int numWSubsets,
	                           int hStartIteration, int hUpdateInterval,
	                           const std::string& out_fname) = 0;

	virtual ProjectorParams& getProjectorParams() = 0;

	static constexpr int DEFAULT_NUM_SUBSETS_UNSET = 1;

protected:
	// Phase management for the W/H updates
	//  Sets the updater in W-update mode and computes the W sensitivity scaling
	virtual void prepareWUpdatePhase() = 0;
	//  Sets the updater in H-update mode, resets the H numerator, computes the
	//  H sensitivity scaling (multiplied by "sensScale") and, if an image-space
	//  PSF is used, applies it to W once for the whole phase
	virtual void prepareHUpdatePhase(float sensScale) = 0;
	//  Puts W back in the MLEM image buffer if the PSF was applied to it
	virtual void leaveHUpdatePhase() = 0;

	// Returns the number of subsets to use for the W updates, given the
	//  argument provided and the value of num_OSEM_subsets
	static int resolveNumWSubsets(int numWSubsets, int numOSEMSubsets);
	void checkAlternatingReconArgs(int numWIterations, int numHSubsets,
	                               int numHIterations, int numWSubsets,
	                               int hStartIteration, int hUpdateInterval,
	                               int numOuterIterations);
	// Whether H is updated on the outer iteration "iter" (numbered from 0)
	static bool isHUpdateIteration(int iter, int hStartIteration,
	                               int hUpdateInterval);

	void resetSensScaling();
	void applyHUpdate();
	void generateWUpdateSensScaling();
	void generateHUpdateSensScaling(const Image& Wimage,
	                                const Image& sensImage);
	void allocateHBasisTmpBuffer();

	std::vector<float> m_cWUpdate;
	// LR sensitivity matrix factor correction
	std::vector<float> m_cHUpdate;
	// LR H Numerator in H update case
	std::unique_ptr<Array2DOwned<float>> mp_HNumerator;
	// True when the MLEM image buffer holds P*W (PSF applied) during an
	//  H-update phase. The original W is then kept in a temporary buffer
	bool m_hPhasePsfApplied = false;
};
}  // namespace yrt
