/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/geometry/TubeOfResponse.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <sstream>
namespace py = pybind11;

namespace yrt
{

void py_setup_tubeofresponse(py::module& m)
{
	auto c = py::class_<TubeOfResponse>(m, "TubeOfResponse");
	c.def(py::init<const Vector3D&, const Vector3D&, const Vector3D&,
	               const Vector3D&, float, float>(),
	      py::arg("p1"), py::arg("p2"), py::arg("n1"), py::arg("n2"),
	      py::arg("crystalSize_trans"), py::arg("crystalSize_z"));
	c.def("setBackLine", &TubeOfResponse::setBackLine);
	c.def("setFrontLine", &TubeOfResponse::setFrontLine);
	c.def("setRightLine", &TubeOfResponse::setRightLine);
	c.def("setLeftLine", &TubeOfResponse::setLeftLine);
	c.def("getAverageLine", &TubeOfResponse::getAverageLine);

	c.def("getLeftLine", &TubeOfResponse::getLeftLine);
	c.def("getRightLine", &TubeOfResponse::getRightLine);
	c.def("getFrontLine", &TubeOfResponse::getFrontLine);
	c.def("getBackLine", &TubeOfResponse::getBackLine);
	c.def("getAvgLine", &TubeOfResponse::getAvgLine);
	c.def_readwrite("thickness_z", &TubeOfResponse::thickness_z);
	c.def_readwrite("thickness_trans", &TubeOfResponse::thickness_trans);
	c.def_readwrite("isMoreHorizontalThanVertical",
	                &TubeOfResponse::isMoreHorizontalThanVertical);
}
}  // namespace yrt
