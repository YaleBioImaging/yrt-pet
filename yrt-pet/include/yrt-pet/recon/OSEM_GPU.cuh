/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/datastruct/image/ImageDevice.cuh"
#include "yrt-pet/datastruct/projection/ProjectionData.hpp"
#include "yrt-pet/operators/ProjectionPsfManagerDevice.cuh"
#include "yrt-pet/operators/Projector.hpp"
#include "yrt-pet/operators/ProjectorUpdaterDevice.cuh"
#include "yrt-pet/recon/Corrector_GPU.cuh"
#include "yrt-pet/recon/OSEM.hpp"
#include "yrt-pet/utils/GPUStream.cuh"


namespace yrt
{

struct RawScannerParams;
struct RawImage;

class OSEM_GPU : public OSEM
{
public:
	explicit OSEM_GPU(const Scanner& pr_scanner);
	~OSEM_GPU() override = default;

	void addImagePSF(const std::string& p_imagePsf_fname,
	                 ImagePSFMode p_imagePSFMode) override;
	void addUniformGaussianImagePSFFromFWHM(
	    float fwhmX, float fwhmY, float fwhmZ, const size_t* kerSizeX = nullptr,
	    const size_t* kerSizeY = nullptr,
	    const size_t* kerSizeZ = nullptr) override;
	void addUniformGaussianImagePSFFromSigma(
	    float sigmaX, float sigmaY, float sigmaZ,
	    const size_t* kerSizeX = nullptr, const size_t* kerSizeY = nullptr,
	    const size_t* kerSizeZ = nullptr) override;

protected:
	// Sens Image generator driver
	void setupProjectorForSensImgGen() override;
	void prepareBuffersForSensImgGen() override;
	std::unique_ptr<Image> generateSensitivityImageForCurrentSubset() override;
	void endSensImgGen() override;

	// Reconstruction driver
	void setupForDynamicRecon() override;
	void setupProjectorForRecon() override;
	void prepareBuffersForRecon() override;
	void loadCurrentSubset(bool forRecon) override;
	void resetEMUpdateImage() override;
	void computeEMUpdateImage() override;
	void applyImageUpdate() override;
	void completeSubset() override;
	void completeMLEMIteration() override;
	void endRecon() override;
	void prepareBatchesForCurrentSubsets() override;

	// Forward and back-project the current subset (all batches), without
	//  applying any image-space PSF
	void computeEMUpdateImageForCurrentSubset();

	// Getters for internal objects
	const cudaStream_t* getAuxStream() const;
	const cudaStream_t* getMainStream() const;

	// Overridden abstract getters
	ImageBase* getSensImageBuffer() override;
	ImageBase* getMLEMImageBuffer() override;
	ImageBase* getEMUpdateImageBuffer() override;
	const Corrector& getCorrector() const override;
	Corrector& getCorrector() override;

	// Abstract member functions
	virtual void setupProjectorUpdater(const ProjectorParams& params);

	// Use 90% of what is available
	static constexpr float DefaultMemoryShare = 0.9f;

	// Helpers
	size_t getMemAvailable(float shareOfMemoryToUse) const;
	size_t getBatchSize(int subsetId, int batchId) const;
	size_t getMaxBatchSize() const;
	int getNumBatchesInSubset(int subsetId) const;

	// Precompute values for batch loading for sensitivity image generation
	void precomputeBatchPropsForSensImgGen(int subsetId, int batchId);
	// Precompute values for batch loading for reconstruction
	void precomputeBatchPropsForRecon(int subsetId, int batchId);
	// Precompute values for batch loading for reconstruction, for the bins
	//  [p_offset, p_offset + p_batchSize[ of the given bin iterator
	void precomputeBatchPropsForRecon(const BinIterator* pp_binIter,
	                                  size_t p_offset, size_t p_batchSize);
	// Transfer projection properties to the device strcture
	void loadPrecomputedBatchPropsToDevice(int subsetId, int batchId,
	                                       GPULaunchConfig launchConfig);
	void loadPrecomputedBatchPropsToDevice(size_t p_batchSize,
	                                       GPULaunchConfig launchConfig);
	// (Re-)allocate the host and device batch buffers (bin loader and
	//  property structure) for the given number of elements
	void allocateBatchBuffers(size_t p_numElements);
	// Release the host and device batch buffers
	void releaseBatchBuffers();
	// (Re-)allocate only the device batch buffer (property structure) for the
	//  given number of elements. The host bin loader keeps its size. Batches
	//  loaded to the device must then not exceed p_numElements
	void allocateDeviceBatchBuffer(size_t p_numElements);
	// Add to sensitivity image for the currently-loaded batch
	void generateSensImageForLoadedBatch(int subsetId, int batchId,
	                                     GPULaunchConfig launchConfig);
	// Add to EM update image for the currently-loaded batch
	void computeEMUpdateImageForLoadedBatch(int subsetId, int batchId,
	                                        GPULaunchConfig launchConfig);

	std::unique_ptr<ImageDeviceOwned> mpd_sensImageBuffer;
	std::unique_ptr<ImageDeviceOwned> mpd_mlemImage;
	// Temporary buffers
	std::unique_ptr<ImageDeviceOwned> mpd_tmpImage1;
	std::unique_ptr<ImageDeviceOwned> mpd_tmpImage2;

	// Buffers used for sensitivity image generation and reconstruction
	std::unique_ptr<BinLoader> mp_binLoader;
	std::unique_ptr<PropStructDevice<ProjectionPropertyType>> mpd_propStruct;
	std::vector<GPUBatchSetup> m_batchSetups;  // One batch setup per subset
	// Maximum number of elements in a batch allowed by the available memory
	size_t m_maxNumElementsInBatch;
	// Number of elements currently allocated in the bin loader and prop struct
	size_t m_allocatedBatchSize;
	// Corrector
	std::unique_ptr<Corrector_GPU> mp_corrector;
	// Objects used for projections
	std::unique_ptr<ProjectionPsfManagerDevice> mp_projPsfManager;
	ProjectorUpdaterDeviceWrapper m_updaterContainer;
	std::unique_ptr<DeviceSynchronizedObject<TimeOfFlightHelper>> mp_tofHelper;

	// This projector is only used as a shortcut to gather the correct
	//  projection properties, not to actually project
	std::unique_ptr<Projector> mp_projector;

private:
	std::set<ProjectionPropertyType> getNeededProperties(bool forRecon) const;

	GPUStream m_mainStream;
	GPUStream m_auxStream;
};

template <bool UseUpdater>
__global__ void computeEMUpdateImage_kernel(
    RawImage forwImage, RawImage emImage, float globalScaleFactor,
    float measurementUniformValue,
    const float* pd_frameDurations,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties, UpdaterPointer pd_updater,
    const TimeOfFlightHelper* pd_tofHelper,
    ProjectionPsfKernelStruct projPsfKernelStruct,
    RawScannerParams scannerParams, int numRays, float denomThreshold,
    ProjectorType projectorType, size_t batchSize);

__global__ void generateSensImage_kernel(
    RawImage sensImage, RawImage attImage,
    const ProjectionPropertyManager* pd_projPropManager,
    const PropertyUnit* pd_projectionProperties,
    ProjectionPsfKernelStruct projPsfKernelStruct,
    RawScannerParams scannerParams, int numRays, ProjectorType projectorType,
    size_t batchSize);

}  // namespace yrt
