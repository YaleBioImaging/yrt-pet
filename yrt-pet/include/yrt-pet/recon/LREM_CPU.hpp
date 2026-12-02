/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

#include "yrt-pet/recon/LREM.hpp"
#include "yrt-pet/recon/OSEM_CPU.hpp"

#include "yrt-pet/operators/OperatorProjectorBase.hpp"
#include "yrt-pet/operators/ProjectorUpdater.hpp"

namespace yrt
{
class LREM_CPU : public OSEM_CPU, public LREM
{
public:
	explicit LREM_CPU(const Scanner& pr_scanner);
	~LREM_CPU() override = default;

	std::unique_ptr<Image>
	    reconstructAlternating(int numWIterations, int numHSubsets,
	                           int numHIterations, int numWSubsets,
	                           int hStartIteration, int hUpdateInterval,
	                           const std::string& out_fname) override;

	void prepareBuffersForRecon() override;
	void resetEMUpdateImage() override;
	void computeEMUpdateImage() override;
	void applyImageUpdate() override;
	void completeSubset() override;
	void endRecon() override;
	void setupForDynamicRecon() override;
	void saveForCurrentIteration() override;

protected:
	ProjectorParams& getProjectorParams() override;
	ImageBase* getEMUpdateImageBuffer() override;

	void prepareWUpdatePhase() override;
	void prepareHUpdatePhase(float sensScale) override;
	void leaveHUpdatePhase() override;

private:
	ProjectorUpdaterLR* getUpdaterLR() const;
};
}  // namespace yrt
