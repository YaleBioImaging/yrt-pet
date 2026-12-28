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

	// Use the stored H projections in the H-update phases of
	//  reconstructAlternating: the per-event, per-rank projections of W are
	//  computed once per H phase (frame-aligned chunks) and reused by every H
	//  iteration and subset. Requires the single-traversal H-update. Frames
	//  larger than the device store are partially stored, the rest is
	//  re-traversed. Enabled by default
	void setUseStoredHProjections(bool p_useStoredHProjections);
	bool getUseStoredHProjections() const;
	// Maximum number of events in the device store of H projections. A
	//  negative value (default) means: as many as the available memory allows
	void setStoredHProjectionsMaxEvents(long long p_maxEvents);
	long long getStoredHProjectionsMaxEvents() const;
	// Information on the last H-update phase of reconstructAlternating
	bool getLastHPhaseUsedStoredProjections() const;
	size_t getLastHPhaseNumChunks() const;
	size_t getLastHPhaseNumPartialFrames() const;

protected:
	ProjectorParams& getProjectorParams() override;
	ImageBase* getEMUpdateImageBuffer() override;
	void setupProjectorUpdater(const ProjectorParams& params) override;

	void prepareWUpdatePhase() override;
	void prepareHUpdatePhase(float sensScale) override;
	void leaveHUpdatePhase() override;

private:
	// Range of bins [binBegin, binEnd[ holding all the events of frames
	//  [frameBegin, frameEnd[. Only the bins [binBegin, binStoredEnd[ are
	//  stored, the others (partially stored frame) are re-traversed for every
	//  subset
	struct HPhaseChunk
	{
		frame_t frameBegin;
		frame_t frameEnd;
		bin_t binBegin;
		bin_t binStoredEnd;
		bin_t binEnd;
	};
	// First and last bin of the events of one dynamic frame
	struct FrameBinRange
	{
		bin_t first;
		bin_t last;
		size_t count;  // 0 for an empty frame
	};

	// Per-frame bin ranges of the input data. Returns false if the frames are
	//  not in increasing, non-overlapping bin ranges
	bool computeFrameBinRanges(std::vector<FrameBinRange>& pr_ranges) const;
	// Frame-aligned chunks of at most p_capacity stored events, tiling all the
	//  frames
	static std::vector<HPhaseChunk>
	    planHPhaseChunks(const std::vector<FrameBinRange>& pr_ranges,
	                     size_t p_capacity);
	// Run all the iterations and subsets of the current H-update phase with
	//  the stored H projections. Returns false (and does nothing) if they
	//  cannot be used. The phase must be prepared (setNumSubsetsForPhase,
	//  prepareHUpdatePhase)
	bool runHPhaseWithStoredProjections(int p_numHIterations);
	// Number of bytes stored per event in the device store
	size_t getStoredHProjectionRecordSize() const;
	// Allocate the device store for p_capacity events. Returns false if the
	//  allocation failed (nothing stays allocated)
	bool allocateStoredHProjections(size_t p_capacity);
	void deallocateStoredHProjections();
	// Compute and store the H projections of the bins [binBegin,
	//  binStoredEnd[ of the chunk
	void storeHProjectionsForChunk(const HPhaseChunk& pr_chunk);
	// Accumulate the H numerator of the subset p_subsetId for the stored
	//  events of the chunk
	void sweepStoredHProjectionsForChunk(const HPhaseChunk& pr_chunk,
	                                     int p_subsetId);
	// Accumulate the H numerator of the subset p_subsetId for the bins
	//  [binStoredEnd, binEnd[ of the chunk, with the single-traversal kernel
	void traverseNonStoredBinsForChunk(const HPhaseChunk& pr_chunk,
	                                   int p_subsetId);
	// H update (and numerator reset) of the frames of the chunk, on the device
	void updateHColumnsForChunk(const HPhaseChunk& pr_chunk);
	// Position of the first stored event of each subset in the store
	void computeStoredSubsetOffsets(const HPhaseChunk& pr_chunk);

	// Whether the single-traversal H-update can be used with the current
	//  settings (Siddon projector, rank small enough, no dual update)
	bool canUseSingleTraversalHUpdate();
	// H numerator accumulation for the current subset (all batches), with the
	//  single-traversal H-update
	void computeHNumeratorForCurrentSubset();
	// H numerator accumulation for the currently-loaded batch
	void computeHNumeratorForLoadedBatch(size_t p_batchSize,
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

	// Duration of every dynamic frame (in seconds), for the H-update kernels
	DeviceArray<float> m_frameDurationsDevice;

	bool m_useSingleTraversalHUpdate = true;

	// Stored H projections
	static constexpr float StoredHProjectionsBatchMemoryShare = 0.1f;
	static constexpr size_t MinStoredHProjectionsEvents = 1ull << 20;
	bool m_useStoredHProjections = true;
	long long m_storedHProjectionsMaxEvents = -1;
	size_t m_storedHProjectionsCapacity = 0ull;
	// Batch size used to load the properties in the stored H-update phase
	size_t m_storedHBatchSize = 0ull;
	// Frame bin ranges, computed once per reconstructAlternating call
	std::vector<FrameBinRange> m_frameBinRanges;
	bool m_frameBinRangesComputed = false;
	bool m_frameBinRangesValid = false;
	// Device store (structure of arrays, "capacity" elements per rank)
	DeviceArray<float> m_storedHProjectionsDevice;  // rank x capacity
	DeviceArray<float> m_storedAdditiveDevice;
	DeviceArray<frame_t> m_storedFramesDevice;
	DeviceArray<float> m_storedMeasurementsDevice;  // non-uniform only
	DeviceArray<float> m_storedPrecorrectionsDevice;  // if precorrection
	DeviceArray<size_t> m_storedSubsetOffsetsDevice;  // numSubsets + 1
	std::vector<size_t> m_storedSubsetOffsets;
	// Information on the last H-update phase
	bool m_lastHPhaseUsedStoredProjections = false;
	size_t m_lastHPhaseNumChunks = 0ull;
	size_t m_lastHPhaseNumPartialFrames = 0ull;
};

// YD: Single-traversal H-update. For each event: one forward-only traversal
//  that keeps the per-rank projections c_r = sum_j a_j W'[r][j], the forward
//  value sum_r H[r][t] c_r, the EM ratio rho (whose denominator includes the
//  duration of frame t, as in the W-update), then H_num[r][t] += rho * c_r,
//  reduced over the lanes of a warp that share the same frame before the
//  (double) atomic add. Equivalent to the forward + backward traversal with
//  ProjectorUpdaterDeviceLR in H-update mode (see
//  handoffs/09_H_update_acceleration_design.md)
__global__ void computeHNumeratorLR_kernel(
    RawImage forwImage, const float* pd_HBasis, double* pd_HNumerator,
    int rank, int numDynamicFrames, float globalScaleFactor,
    float measurementUniformValue, const float* pd_frameDurations,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    const TimeOfFlightHelper* pd_tofHelper, RawScannerParams scannerParams,
    int numRays, float denomThreshold, size_t batchSize);

// YD: Stored H projections. Same traversal as computeHNumeratorLR_kernel, but
//  stores d_r = c_r * (global scale * sensitivity * attenuation), the additive
//  term (randoms + scatter), the frame, and if needed the measurement and the
//  attenuation precorrection, at the event's position in the store. The
//  events of the chunk are grouped by subset (bin % numSubsets) in the store.
//  Skipped events are stored with frame -1
__global__ void storeHProjectionsLR_kernel(
    RawImage forwImage, int rank, float globalScaleFactor,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    const TimeOfFlightHelper* pd_tofHelper, RawScannerParams scannerParams,
    int numRays, size_t batchSize, bin_t batchFirstBin, bin_t chunkFirstBin,
    int numSubsets, const size_t* pd_subsetOffsets, frame_t chunkFrameBegin,
    frame_t chunkFrameEnd, size_t capacity, float* pd_storedProjections,
    float* pd_storedAdditive, frame_t* pd_storedFrames,
    float* pd_storedMeasurements, float* pd_storedPrecorrections);

// YD: H numerator accumulation from the stored H projections of the slots
//  [firstSlot, firstSlot + numSlots[, without projector:
//  q = (sum_r H[r][t] d_r + additive) * frameDuration[t] * precorrection,
//  H_num[r][t] += (measurement / q) * d_r
__global__ void sweepStoredHProjectionsLR_kernel(
    const float* pd_HBasis, double* pd_HNumerator, int rank,
    int numDynamicFrames, float measurementUniformValue,
    const float* pd_frameDurations, float denomThreshold, size_t capacity,
    size_t firstSlot, size_t numSlots,
    const float* pd_storedProjections, const float* pd_storedAdditive,
    const frame_t* pd_storedFrames, const float* pd_storedMeasurements,
    const float* pd_storedPrecorrections);

// YD: H update of the frames [frameBegin, frameEnd[ on the device, with the
//  same arithmetic as LREM::applyHUpdate, then reset of their numerator:
//  H[r][t] = H[r][t] * (float(H_num[r][t]) * cHInv[r])
__global__ void updateHColumnsLR_kernel(float* pd_HBasis,
                                        double* pd_HNumerator,
                                        const float* pd_cHInv, int rank,
                                        int numDynamicFrames,
                                        frame_t frameBegin, frame_t frameEnd);

}  // namespace yrt
