/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/OSEM_GPU.cuh"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_osem_gpu(pybind11::module& m)
{
	auto c = py::class_<OSEM_GPU, OSEM>(m, "OSEM_GPU");
}
}  // namespace yrt
