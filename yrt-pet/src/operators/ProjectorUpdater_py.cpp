/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/ProjectorUpdater.hpp"

#include "yrt-pet/datastruct/image/Image.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

#include <utility>

namespace py = pybind11;

namespace yrt
{
void py_setup_projectorupdater(py::module& m)
{
	auto c = py::class_<ProjectorUpdater, std::shared_ptr<ProjectorUpdater>>(
	    m, "ProjectorUpdater");
	c.def(
	    "forwardUpdate",
	    [](ProjectorUpdater& self, float weight, Image* in_image, int offset_x,
	       frame_t dynamicFrame, size_t numVoxelsPerFrame) -> float
	    {
		    return self.forwardUpdate(weight, in_image->getRawPointer(),
		                              offset_x, dynamicFrame,
		                              numVoxelsPerFrame);
	    },
	    py::arg("weight"), py::arg("in_image"), py::arg("offset_x"),
	    py::arg("dynamicFrame") = 0, py::arg("numVoxelsPerFrame") = 0);
	c.def(
	    "backUpdate",
	    [](ProjectorUpdater& self, float value, float weight, Image* in_image,
	       int offset_x, frame_t dynamicFrame, size_t numVoxelsPerFrame,
	       int threadId) -> void
	    {
		    self.backUpdate(value, weight, in_image->getRawPointer(), offset_x,
		                    dynamicFrame, numVoxelsPerFrame, threadId);
	    },
	    py::arg("value"), py::arg("weight"), py::arg("in_image"),
	    py::arg("offset_x"), py::arg("dynamicFrame") = 0,
	    py::arg("numVoxelsPerFrame") = 0, py::arg("threadId") = 0);

	// Default updater
	auto def_upd_4d = py::class_<ProjectorUpdaterDefault4D, ProjectorUpdater,
	                             std::shared_ptr<ProjectorUpdaterDefault4D>>(
	    m, "ProjectorUpdaterDefault4D");
	def_upd_4d.def(py::init<>());

	// LR updater
	auto lr_upd = py::class_<ProjectorUpdaterLR, ProjectorUpdater,
	                         std::shared_ptr<ProjectorUpdaterLR>>(
	    m, "ProjectorUpdaterLR");

	lr_upd.def(py::init<Array2DOwned<float>&>());
	lr_upd.def("getHBasisCopy", &ProjectorUpdaterLR::getHBasisCopy);

	lr_upd.def("setHBasis", &ProjectorUpdaterLR::setHBasis);

	lr_upd.def("setUpdateH", [](ProjectorUpdaterLR& self, bool updateH)
	           { self.setUpdateH(updateH); });

	lr_upd.def("getUpdateH", &ProjectorUpdaterLR::getUpdateH);
}
}  // namespace yrt
