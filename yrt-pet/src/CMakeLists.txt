project(src)

# List source files explicitly
set(SOURCES
    datastruct/projection/BinIterator.cpp
    datastruct/projection/DynamicFraming.cpp
    datastruct/projection/Histogram.cpp
    datastruct/projection/Histogram3D.cpp
    datastruct/projection/ListMode.cpp
    datastruct/projection/ListModeLUT.cpp
    datastruct/projection/ListModeLUTDOI.cpp
    datastruct/projection/LORMotion.cpp
    datastruct/projection/ProjectionData.cpp
    datastruct/projection/BinFilter.cpp
    datastruct/projection/BinLoader.cpp
    datastruct/projection/Constraints.cpp
    datastruct/projection/ProjectionList.cpp
    datastruct/projection/RandomsHistogram.cpp
    datastruct/projection/SparseHistogram.cpp
    datastruct/projection/UniformHistogram.cpp
    datastruct/projection/ProjectionProperties.cpp
    datastruct/scanner/DetCoord.cpp
    datastruct/scanner/DetectorMask.cpp
    datastruct/scanner/DetectorSetup.cpp
    datastruct/scanner/DetRegular.cpp
    datastruct/scanner/Scanner.cpp
    datastruct/image/Image.cpp
    datastruct/image/ImageBase.cpp
    datastruct/image/ImageParams.cpp
    datastruct/image/nifti/nifti1_io.cpp
    datastruct/image/nifti/znzlib.cpp
    datastruct/IO.cpp
    geometry/Cylinder3D.cpp
    geometry/Line3D.cpp
    geometry/Matrix.cpp
    geometry/MultiRayGenerator.cpp
    geometry/Plane3D.cpp
    geometry/TransformUtils.cpp
    geometry/TubeOfResponse.cpp
    geometry/Vector3D.cpp
    kernel/Kernel.cpp
    kinetic/SRTM.cpp
    operators/Operator.cpp
    operators/ProjectorParams.cpp
    operators/OperatorProjectorBase.cpp
    operators/OperatorProjector.cpp
    operators/ProjectorUpdater.cpp
    operators/OperatorPsf.cpp
    operators/OperatorVarPsf.cpp
    operators/Projector.cpp
    operators/ProjectorSiddon.cpp
    operators/ProjectorDD.cpp
    operators/ProjectionPsfManager.cpp
    operators/SparseProjection.cpp
    operators/TimeOfFlight.cpp
    operators/Variable.cpp
    recon/Corrector.cpp
    recon/Corrector_CPU.cpp
    recon/OSEM.cpp
    recon/OSEM_CPU.cpp
    recon/LREM.cpp
    recon/LREM_CPU.cpp
    recon/RawParameters.cpp
    scatter/Crystal.cpp
    scatter/ScatterEstimator.cpp
    scatter/ScatterSpace.cpp
    scatter/SingleScatterSimulator.cpp
    utils/Assert.cpp
    utils/FileReader.cpp
    utils/Logger.cpp
    utils/ProgressDisplay.cpp
    utils/ProgressDisplayMultiThread.cpp
    utils/RangeList.cpp
    utils/ImageUtils.cpp
    utils/ReconstructionUtils.cpp
    utils/Timer.cpp
    utils/Tools.cpp
    utils/Utilities.cpp
    utils/Version.cpp)

# cuda
if (USE_CUDA)
    set(SOURCES "${SOURCES}"
        datastruct/scanner/ScannerDevice.cu
        datastruct/image/ImageDevice.cu
        datastruct/image/ImageSpaceKernels.cu
        datastruct/projection/LORsDevice.cu
        datastruct/projection/ProjectionListDevice.cu
        operators/ProjectionSpaceKernels.cu
        operators/DeviceSynchronized.cu
        operators/OperatorProjectorDevice.cu
        operators/OperatorPsfDevice.cu
        operators/OperatorVarPsfDevice.cu
        operators/OperatorProjectorDD_GPU.cu
        operators/OperatorProjectorSiddon_GPU.cu
        operators/ProjectionPsfManagerDevice.cu
        recon/Corrector_GPU.cu
        recon/OSEM_GPU.cu
        recon/LREM_GPU.cu
        scatter/ScatterDeviceKernels.cu
        scatter/SingleScatterSimulatorGPU.cu
        utils/GPUStream.cu
        utils/GPUTypes.cu
        utils/GPUUtils.cu
        utils/GPUKernelUtils.cu
        utils/PageLockedBuffer.cu
        utils/ReconstructionUtilsDevice.cu
        utils/ImageUtilsDevice.cu)
endif ()

define_yrtpet_lib("${SOURCES}")

if (USE_CUDA)
    set_property(TARGET ${YRTPET_LIB_NAME} PROPERTY CUDA_ARCHITECTURES ${YRTPET_CUDA_ARCHITECTURES})
endif ()

# pybind111
if (BUILD_PYBIND11)
    file(GLOB_RECURSE SOURCES_PYBIND11 CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/*_py.cpp")
    list(APPEND SOURCES_PYBIND11 pybind11.cpp)
    if (USE_CUDA)
        file(GLOB_RECURSE SOURCES_PYBIND11_CUDA CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/*_py.cu")
        list(APPEND SOURCES_PYBIND11 ${SOURCES_PYBIND11_CUDA})
    endif ()
    define_target_pybind11(py${YRTPET_LIB_NAME} "${SOURCES_PYBIND11}" ${CMAKE_SOURCE_DIR})
endif ()
