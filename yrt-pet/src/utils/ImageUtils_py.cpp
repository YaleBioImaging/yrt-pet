/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/ImageUtils.hpp"

#include "yrt-pet/datastruct/projection/LORMotion.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_imageutils(pybind11::module& m)
{
	auto fillShapeDescription = [](const std::string& shapeName)
	{
		return "Fill a given image with " + shapeName +
		       " given its parameters. This function will increment the "
		       "inside of the shape by `value`.";
	};
	m.def("fillCircle", &util::fillCircle, "image"_a, "value"_a, "center_x"_a,
	      "center_y"_a, "radius"_a, "z_slice"_a = 0, "dynamic_frame"_a = 0,
	      fillShapeDescription("a circle").c_str());
	m.def("fillEllipse", &util::fillEllipse, "image"_a, "value"_a, "center_x"_a,
	      "center_y"_a, "semi_axis_x"_a, "semi_axis_y"_a, "angle"_a = 0.0f,
	      "z_slice"_a = 0, "dynamic_frame"_a = 0,
	      fillShapeDescription("an ellipse").c_str());
	m.def("fillSphere", &util::fillSphere, "image"_a, "value"_a, "center_x"_a,
	      "center_y"_a, "center_z"_a, "radius"_a, "dynamic_frame"_a = 0,
	      fillShapeDescription("a sphere").c_str());
	m.def("fillEllipsoid", &util::fillEllipsoid, "image"_a, "value"_a,
	      "center_x"_a, "center_y"_a, "center_z"_a, "semi_axis_x"_a,
	      "semi_axis_y"_a, "semi_axis_z"_a, "dynamic_frame"_a = 0,
	      fillShapeDescription("an ellipsoid").c_str());

	auto getShapeDescription = [](const std::string& shapeName)
	{
		return "Create an image, fill it with " + shapeName +
		       " given its parameters and return it.";
	};
	m.def("getCircleImage", &util::getCircleImage, "img_params"_a, "value"_a,
	      "center_x"_a, "center_y"_a, "radius"_a,
	      getShapeDescription("a circle").c_str());
	m.def("getEllipseImage", &util::getEllipseImage, "img_params"_a, "value"_a,
	      "center_x"_a, "center_y"_a, "semi_axis_x"_a, "semi_axis_y"_a,
	      "angle"_a = 0.0f, getShapeDescription("an ellipse").c_str());
	m.def("getSphereImage", &util::getSphereImage, "img_params"_a, "value"_a,
	      "center_x"_a, "center_y"_a, "center_z"_a, "radius"_a,
	      getShapeDescription("a sphere").c_str());
	m.def("getEllipsoidImage", &util::getEllipsoidImage, "img_params"_a,
	      "value"_a, "center_x"_a, "center_y"_a, "center_z"_a, "semi_axis_x"_a,
	      "semi_axis_y"_a, "semi_axis_z"_a,
	      getShapeDescription("an ellipsoid").c_str());

	m.def("timeAverageMoveImage",
	      static_cast<std::unique_ptr<ImageOwned> (*)(
	          const LORMotion&, const Image*)>(&util::timeAverageMoveImage),
	      "lor_motion"_a, "unmoved_image"_a,
	      "Blur a given image based on given motion information. Return the "
	      "resulting image.");

	m.def(
	    "timeAverageMoveImage",
	    static_cast<void (*)(const LORMotion&, const Image*, Image*, frame_t)>(
	        &util::timeAverageMoveImage),
	    "lor_motion"_a, "unmoved_image"_a, "out_image"_a,
	    "out_dynamic_frame"_a = 0,
	    "Blur a given image based on given motion information. Write directly "
	    "in \"out_image\" in the dynamic frame \"out_dynamic_frame\".");

	m.def("timeAverageMoveImage",
	      static_cast<std::unique_ptr<ImageOwned> (*)(
	          const LORMotion&, const Image*, timestamp_t, timestamp_t)>(
	          &util::timeAverageMoveImage),
	      "lor_motion"_a, "unmoved_image"_a, "time_start"_a, "time_stop"_a,
	      "Blur a given image based on given motion information. Return the "
	      "resulting image. Use \"time_start\" and \"time_stop\" to define how "
	      "motion frames are selected and weighted.");

	m.def("timeAverageMoveImage",
	      static_cast<void (*)(const LORMotion&, const Image*, Image*,
	                           timestamp_t, timestamp_t, frame_t)>(
	          &util::timeAverageMoveImage),
	      "lor_motion"_a, "unmoved_image"_a, "out_image"_a, "time_start"_a,
	      "time_stop"_a, "out_dynamic_frame"_a = 0,
	      "Blur a given image based on given motion information. Write "
	      "directly in \"out_image\" in the dynamic frame "
	      "\"out_dynamic_frame\". Use \"time_start\" and \"time_stop\" to "
	      "define how motion frames are selected and weighted.");

	m.def("timeAverageMoveImageDynamic",
	      static_cast<std::unique_ptr<ImageOwned> (*)(
	          const LORMotion& lorMotion, const Image* unmovedImage,
	          const DynamicFraming& dynamicFraming)>(
	          &util::timeAverageMoveImageDynamic),
	      "lor_motion"_a, "unmoved_image"_a, "dynamic_framing"_a,
	      "Blur a given image based on the given motion information, but "
	      "follow the dynamic framing provided. The dynamic framing provided "
	      "will be used to select the motion frames to use for each blurring. "
	      "This is used for generating a 4-dimensional sensitivity image "
	      "with both a dynamic framing and rigid motion correction. Return the "
	      "resulting image.");
	m.def("timeAverageMoveImageDynamic",
	      static_cast<void (*)(const LORMotion&, const Image*, Image*,
	                           const DynamicFraming&)>(
	          &util::timeAverageMoveImageDynamic),
	      "lor_motion"_a, "unmoved_image"_a, "out_image"_a, "dynamic_framing"_a,
	      "Blur a given image based on the given motion information, but "
	      "follow the dynamic framing provided. The dynamic framing provided "
	      "will be used to select the motion frames to use for each blurring. "
	      "This is used for generating a 4-dimensional sensitivity image "
	      "with both a dynamic framing and rigid motion correction. The "
	      "resulting image will be written in \"out_image\".");
}
}  // namespace yrt
