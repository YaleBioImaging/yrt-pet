/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/ReconstructionUtilsDevice.cuh"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_reconstructionutilsdevice(pybind11::module& m)
{
	m.def(
	    "createOperatorProjectorDevice",
	    [](const ProjectorParams& projParams, const BinIterator& binIter,
	       const std::vector<Constraint*>& constraints)
	    {
		    return util::createOperatorProjectorDevice(
		        projParams, binIter, constraints, nullptr, nullptr);
	    },
	    "proj_params"_a, "bin_iter"_a,
	    "constraints"_a = std::vector<Constraint*>());
}
}  // namespace yrt
