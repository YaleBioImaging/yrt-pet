/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/ReconstructionUtils.hpp"

#include "yrt-pet/datastruct/projection/ListModeLUT.hpp"
#include "yrt-pet/operators/OperatorProjector.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_reconstructionutils(pybind11::module& m)
{
	m.def("histogram3DToListModeLUT", &util::histogram3DToListModeLUT,
	      "histo"_a, "lm_out"_a, "num_events"_a = 0);
	m.def("compareListModes", &util::compareListModes, "lm1"_a, "lm2"_a);

	m.def(
	    "convertToHistogram3D",
	    [](const Histogram& dat, Histogram3D& histoOut,
	       const DetectorMask* detectorMask) {
		    util::convertToHistogram3D<false, true>(dat, histoOut,
		                                            detectorMask);
	    },
	    "histo_input"_a, "histo_out"_a, "detector_mask"_a = nullptr);
	m.def(
	    "convertToHistogram3D",
	    [](const ListMode& dat, Histogram3D& histoOut,
	       const DetectorMask* detectorMask) {
		    util::convertToHistogram3D<true, true>(dat, histoOut, detectorMask);
	    },
	    "listmode_input"_a, "histo_out"_a, "detector_mask"_a = nullptr);
	m.def(
	    "convertToHistogram3D",
	    [](const ProjectionList& dat, Histogram3D& histoOut,
	       const DetectorMask* detectorMask) {
		    util::convertToHistogram3D<true, true>(dat, histoOut, detectorMask);
	    },
	    "projectionlist_input"_a, "histo_out"_a, "detector_mask"_a = nullptr);

	m.def(
	    "convertToHistogram3D",
	    [](const Histogram& dat, const DetectorMask* detectorMask)
	    { return util::convertToHistogram3D<false, true>(dat, detectorMask); },
	    "histo_input"_a, "detector_mask"_a = nullptr);
	m.def(
	    "convertToHistogram3D",
	    [](const ListMode& dat, const DetectorMask* detectorMask)
	    { return util::convertToHistogram3D<true, true>(dat, detectorMask); },
	    "listmode_input"_a, "detector_mask"_a = nullptr);
	m.def(
	    "convertToHistogram3D",
	    [](const ProjectionList& dat, const DetectorMask* detectorMask)
	    { return util::convertToHistogram3D<true, true>(dat, detectorMask); },
	    "projectionlist_input"_a, "detector_mask"_a = nullptr);

	m.def("convertToListModeLUT", &util::convertToListModeLUT<true>,
	      "listmode"_a, "detector_mask"_a = nullptr);

	m.def("doesDynamicFramingMatch", &util::doesDynamicFramingMatch,
	      "data_input"_a, "params"_a);

	m.def(
	    "createOSEM",
	    [](const Scanner& scanner, bool useGPU, bool isLowRank)
	    {
		    auto osem = util::createOSEM(scanner, useGPU, isLowRank);
		    osem->enableNeedToMakeCopyOfSensImage();
		    return osem;
	    },
	    "scanner"_a, "use_gpu"_a = false, "is_low_rank"_a = false);

	m.def(
	    "createOperatorProjector",
	    [](const ProjectorParams& projParams, const BinIterator* binIter,
	       const std::vector<Constraint*>& constraints)
	    {
		    return std::make_unique<OperatorProjector>(projParams, binIter,
		                                               constraints);
	    },
	    "proj_params"_a, "bin_iter"_a,
	    "constraints"_a = std::vector<Constraint*>(),
	    "Helper function that create a projection operator. This function will "
	    "simply call the constructor of OperatorProjector");

	m.def("getFullTimeRange", util::getFullTimeRange, "lor_motion"_a,
	      "Get the maximum time range occupied by an LORMotion");

	m.def("generateTORRandomDOI", &util::generateTORRandomDOI, "scanner"_a,
	      "d1"_a, "d2"_a, "vmax"_a);

	m.def("forwProject",
	      static_cast<void (*)(const Scanner& scanner, const Image& img,
	                           ProjectionData& projData,
	                           ProjectorType projectorType, bool useGPU)>(
	          &util::forwProject),
	      "scanner"_a, "img"_a, "proj_data"_a,
	      "projector_type"_a = ProjectorType::SIDDON, "use_gpu"_a = false);
	m.def("forwProject",
	      static_cast<void (*)(
	          const Scanner& scanner, const Image& img,
	          ProjectionData& projData, const BinIterator& binIterator,
	          ProjectorType projectorType, bool useGPU)>(&util::forwProject),
	      "scanner"_a, "img"_a, "proj_data"_a, "bin_iter"_a,
	      "projector_type"_a = ProjectorType::SIDDON, "use_gpu"_a = false);
	m.def("forwProject",
	      static_cast<void (*)(const Image& img, ProjectionData& projData,
	                           const ProjectorParams& projParams,
	                           const BinIterator& binIter, bool useGPU)>(
	          &util::forwProject),
	      "img"_a, "proj_data"_a, "proj_params"_a, "bin_iter"_a,
	      "use_gpu"_a = false);

	m.def("backProject",
	      static_cast<void (*)(const Scanner& scanner, Image& img,
	                           const ProjectionData& projData,
	                           ProjectorType projectorType, bool useGPU)>(
	          &util::backProject),
	      "scanner"_a, "img"_a, "proj_data"_a,
	      "projector_type"_a = ProjectorType::SIDDON, "use_gpu"_a = false);
	m.def("backProject",
	      static_cast<void (*)(
	          const Scanner& scanner, Image& img,
	          const ProjectionData& projData, const BinIterator& binIterator,
	          ProjectorType projectorType, bool useGPU)>(&util::backProject),
	      "scanner"_a, "img"_a, "proj_data"_a, "bin_iter"_a,
	      "projector_type"_a = ProjectorType::SIDDON, "use_gpu"_a = false);
	m.def("backProject",
	      static_cast<void (*)(Image& img, const ProjectionData& projData,
	                           const ProjectorParams& projParams,
	                           const BinIterator& binIter, bool useGPU)>(
	          &util::backProject),
	      "img"_a, "proj_data"_a, "proj_params"_a, "bin_iter"_a,
	      "use_gpu"_a = false);
}
}  // namespace yrt
