/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

#include "yrt-pet/recon/LREM.hpp"
#include "yrt-pet/recon/OSEM_GPU.cuh"

namespace yrt
{

class LREM_GPU : public OSEM_GPU, public LREM
{
public:
	explicit LREM_GPU(const Scanner& pr_scanner);
	~LREM_GPU() override = default;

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

	// Use the single-traversal H-update (one forward-only traversal per
	//  event, per-rank accumulation, warp-reduced atomics) when it is
	//  supported. When disabled, the H-update goes through the projector
	//  updater (forward + backward traversal). Enabled by default
	void setUseSingleTraversalHUpdate(bool p_useSingleTraversalHUpdate);
	bool getUseSingleTraversalHUpdate() const;

protected:
	ProjectorParams& getProjectorParams() override;
	ImageBase* getEMUpdateImageBuffer() override;
	void setupProjectorUpdater(const ProjectorParams& params) override;

	void prepareWUpdatePhase() override;
	void prepareHUpdatePhase(float sensScale) override;
	void leaveHUpdatePhase() override;

private:
	// Whether the single-traversal H-update can be used with the current
	//  settings (Siddon projector, rank small enough, no dual update)
	bool canUseSingleTraversalHUpdate();
	// H numerator accumulation for the current subset (all batches), with the
	//  single-traversal H-update
	void computeHNumeratorForCurrentSubset();
	// H numerator accumulation for the currently-loaded batch
	void computeHNumeratorForLoadedBatch(int subsetId, int batchId,
	                                     GPULaunchConfig launchConfig);

	void generateHUpdateSensScalingInternal();
	void sync_cWUpdateDeviceToHost();  // TODO: Uniformize name
	void sync_cWUpdateHostToDevice();
	void syncHostToDeviceHBasis();
	void syncDeviceToHostHBasis();
	void syncHostToDeviceHBasisWrite();
	void syncDeviceToHostHBasisWrite();

	// LR sensitivity matrix factor correction
	DeviceArray<float> m_cWUpdateDevice;
	DeviceArray<float> m_cHUpdateDevice;

	bool m_useSingleTraversalHUpdate = true;
};

// YD: Single-traversal H-update. For each event: one forward-only traversal
//  that keeps the per-rank projections c_r = sum_j a_j W'[r][j], the forward
//  value sum_r H[r][t] c_r, the EM ratio rho, then H_num[r][t] += rho * c_r,
//  reduced over the lanes of a warp that share the same frame before the
//  (double) atomic add. Equivalent to the forward + backward traversal with
//  ProjectorUpdaterDeviceLR in H-update mode (see
//  handoffs/09_H_update_acceleration_design.md)
__global__ void computeHNumeratorLR_kernel(
    CUImage forwImage, const float* pd_HBasis, double* pd_HNumerator,
    int rank, int numDynamicFrames, float globalScaleFactor,
    float measurementUniformValue,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    const TimeOfFlightHelper* pd_tofHelper, CUScannerParams scannerParams,
    int numRays, float denomThreshold, size_t batchSize);

}  // namespace yrt
