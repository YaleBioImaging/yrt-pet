/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/Constraints.hpp"

#include "yrt-pet/datastruct/scanner/Scanner.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace yrt
{

void py_setup_constraints(py::module& m)
{
	auto c = py::class_<Constraint>(m, "Constraint");
	auto c_AngleDiffIndex = py::class_<ConstraintAngleDiffIndex, Constraint>(
	    m, "ConstraintAngleDiffIndex");
	c_AngleDiffIndex.def(py::init<int>(), py::arg("minAngleDiffIdx"));
	auto c_AngleDiffDeg = py::class_<ConstraintAngleDiffDeg, Constraint>(
	    m, "ConstraintAngleDiffDeg");
	c_AngleDiffDeg.def(py::init<float>(), py::arg("minAngleDiffDeg"));
	auto c_BlockDiffIndex = py::class_<ConstraintBlockDiffIndex, Constraint>(
	    m, "ConstraintBlockDiffIndex");
	c_BlockDiffIndex.def(py::init<int>(), py::arg("minBlockDiffIdx"));
	auto c_DetectorMask = py::class_<ConstraintDetectorMask, Constraint>(
	    m, "ConstraintDetectorMask");
	c_DetectorMask.def(py::init<const Scanner*>(), py::arg("scanner"));
	c_DetectorMask.def(py::init<const DetectorMask*>(), py::arg("detmask"));
}
}  // namespace yrt
