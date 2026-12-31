/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/GPUUtils.cuh"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_gpuutils(py::module& m)
{
	m.def("getAvailableVRAM", &globals::getAvailableVRAM, "verbose"_a = false);
}
}  // namespace yrt
