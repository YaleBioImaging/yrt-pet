/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorProjectorDD_GPU.cuh"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_operatorprojectordd_gpu(py::module& m)
{
	auto c = py::class_<OperatorProjectorDD_GPU, OperatorProjectorDevice>(
	    m, "OperatorProjectorDD_GPU");
	c.def(py::init<const ProjectorParams&, const BinIterator*>(),
	      "proj_params"_a, "bin_iter"_a = nullptr);
	c.def(py::init<const ProjectorParams&, const BinIterator*,
	               std::vector<Constraint*>>(),
	      "proj_params"_a, "bin_iter"_a, "constraints"_a);
	c.def(py::init<const ProjectorParams&>(), "proj_params"_a);
}
}  // namespace yrt
