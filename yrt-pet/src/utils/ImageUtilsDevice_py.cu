/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/ImageUtilsDevice.cuh"

#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/datastruct/projection/LORMotion.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_imageutilsdevice(pybind11::module& m)
{
	m.def(
		"timeAverageMoveImageDevice",
		[](const LORMotion& lorMotion, const ImageBase* unmovedImage)
		{
			return util::timeAverageMoveImageDevice(lorMotion, unmovedImage,
													{nullptr, true});
		},
		"lor_motion"_a, "unmoved_sens_image"_a,
		"Blur a given image based on given motion information using the GPU");
	m.def(
		"timeAverageMoveImageDevice",
		[](const LORMotion& lorMotion, const ImageBase* unmovedImage,
		   timestamp_t timeStart, timestamp_t timeStop)
		{
			return util::timeAverageMoveImageDevice(
				lorMotion, unmovedImage, timeStart, timeStop, {nullptr, true});
		},
		"lor_motion"_a, "unmoved_sens_image"_a, "time_start"_a, "time_stop"_a,
		"Blur a given image based on given motion information using the GPU");
}
}  // namespace yrt
