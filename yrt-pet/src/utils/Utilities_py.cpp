/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/Utilities.hpp"

#include "yrt-pet/geometry/TransformUtils.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Types.hpp"

#include <sstream>
#include <iomanip>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace py::literals;

namespace yrt
{
void py_setup_utilities(py::module& m)
{
	m.def("compiledWithCuda", &util::compiledWithCuda);

	auto c_transform = py::class_<transform_t>(m, "transform_t");
	c_transform.def(py::init(
	                    [](const py::tuple& transformTuple)
	                    {
		                    ASSERT_MSG(transformTuple.size() == 12,
		                               "Transform tuple misformed");

		                    transform_t transform{};
		                    transform.r00 = py::cast<float>(transformTuple[0]);
		                    transform.r01 = py::cast<float>(transformTuple[1]);
		                    transform.r02 = py::cast<float>(transformTuple[2]);
		                    transform.tx = py::cast<float>(transformTuple[3]);
		                    transform.r10 = py::cast<float>(transformTuple[4]);
		                    transform.r11 = py::cast<float>(transformTuple[5]);
		                    transform.r12 = py::cast<float>(transformTuple[6]);
		                    transform.ty = py::cast<float>(transformTuple[7]);
		                    transform.r20 = py::cast<float>(transformTuple[8]);
		                    transform.r21 = py::cast<float>(transformTuple[9]);
		                    transform.r22 = py::cast<float>(transformTuple[10]);
		                    transform.tz = py::cast<float>(transformTuple[11]);

		                    return transform;
	                    }),
	                "transform_as_tuple"_a,
	                "Initialize transform_t object from tuple. Format: (r00, "
	                "r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz)");
	c_transform.def("toTuple",
	                [](const transform_t& self)
	                {
		                return py::make_tuple(self.r00, self.r01, self.r02,
		                                      self.tx, self.r10, self.r11,
		                                      self.r12, self.ty, self.r20,
		                                      self.r21, self.r22, self.tz);
	                });
	c_transform.def(
	    "__repr__",
	    [](const transform_t& self)
	    {
		    std::stringstream ss;
		    ss << std::fixed << std::setprecision(6);
		    ss << "rotation matrix:\n";
		    ss << self.r00 << " " << self.r01 << " " << self.r02 << "\n";
		    ss << self.r10 << " " << self.r11 << " " << self.r12 << "\n";
		    ss << self.r20 << " " << self.r21 << " " << self.r22 << "\n";
		    ss << "translation vector:\n[";
		    ss << self.tx << " " << self.ty << " " << self.tz << "]\n";
		    return ss.str();
	    });
	c_transform.def("getTranslation", [](const transform_t& self)
	                { return py::make_tuple(self.tx, self.ty, self.tz); });
	c_transform.def("getRotationMatrix",
	                [](const transform_t& self)
	                {
		                return py::make_tuple(self.r00, self.r01, self.r02,
		                                      self.r10, self.r11, self.r12,
		                                      self.r20, self.r21, self.r22);
	                });
	c_transform.def("getInverse", [](const transform_t& self)
	                { return util::invertTransform(self); });

	auto c_detpair = py::class_<det_pair_t>(m, "det_pair_t");
	c_detpair.def(py::init(
	                  [](const py::tuple& pair)
	                  {
		                  ASSERT_MSG(pair.size() == 2,
		                             "detector pair misformed");
		                  det_pair_t detPair{};
		                  detPair.d1 = py::cast<det_id_t>(pair[0]);
		                  detPair.d2 = py::cast<det_id_t>(pair[1]);
		                  return detPair;
	                  }),
	              "detector_pair"_a);
	c_detpair.def(
	    py::init([](det_id_t d1, det_id_t d2) { return det_pair_t{d1, d2}; }),
	    "d1"_a, "d2"_a);

	c_detpair.def("toTuple", [](const det_pair_t& self)
	              { return py::make_tuple(self.d1, self.d2); });
}
}  // namespace yrt
