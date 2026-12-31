/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorPsf.hpp"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_operatorpsf(py::module& m)
{
	auto c = py::class_<OperatorPsf, Operator>(m, "OperatorPsf");
	c.def(py::init<>());
	c.def(py::init<const std::string&>(), "fname"_a);
	c.def(py::init<const std::vector<float>&, const std::vector<float>&,
	               const std::vector<float>&>(),
	      "kernel_x"_a, "kernel_y"_a, "kernel_z"_a);

	c.def_static("createGaussianKernel1D", &OperatorPsf::createGaussianKernel1D,
	             "sigma"_a, "voxel_size"_a, "kernel_size"_a);
	c.def_static("createGaussianFromFWHM", &OperatorPsf::createGaussianFromFWHM,
	             "fwhm_x"_a, "fwhm_y"_a, "fwhm_z"_a, "vx"_a, "vy"_a, "vz"_a,
	             "kernel_size_x"_a, "kernel_size_y"_a, "kernel_size_z"_a);
	c.def_static("createGaussianFromSigma",
	             &OperatorPsf::createGaussianFromSigma, "sigma_x"_a,
	             "sigma_y"_a, "sigma_z"_a, "vx"_a, "vy"_a, "vz"_a,
	             "kernel_size_x"_a, "kernel_size_y"_a, "kernel_size_z"_a);

	c.def_static(
	    "createGaussianKernel1D",
	    [](float sigma, float voxelSize)
	    {
		    return OperatorPsf::createGaussianKernel1D(sigma, voxelSize,
		                                               nullptr);
	    },
	    "sigma"_a, "voxel_size"_a);
	c.def_static(
	    "createGaussianFromFWHM",
	    [](float fwhmX, float fwhmY, float fwhmZ, float vx, float vy, float vz)
	    {
		    return OperatorPsf::createGaussianFromFWHM(
		        fwhmX, fwhmY, fwhmZ, vx, vy, vz, nullptr, nullptr, nullptr);
	    },
	    "fwhm_x"_a, "fwhm_y"_a, "fwhm_z"_a, "vx"_a, "vy"_a, "vz"_a);
	c.def_static(
	    "createGaussianFromSigma",
	    [](float sigmaX, float sigmaY, float sigmaZ, float vx, float vy,
	       float vz)
	    {
		    return OperatorPsf::createGaussianFromSigma(
		        sigmaX, sigmaY, sigmaZ, vx, vy, vz, nullptr, nullptr, nullptr);
	    },
	    "sigma_x"_a, "sigma_y"_a, "sigma_z"_a, "vx"_a, "vy"_a, "vz"_a);

	c.def("readFromFile", &OperatorPsf::readFromFile, "fname"_a);
	c.def("convolve", &OperatorPsf::convolve, "in"_a, "out"_a, "kernel_x"_a,
	      "kernel_y"_a, "kernel_z"_a);
	c.def(
	    "applyA", [](OperatorPsf& self, const Image* img_in, Image* img_out)
	    { self.applyA(img_in, img_out); }, "img_in"_a, "img_out"_a);
	c.def(
	    "applyAH", [](OperatorPsf& self, const Image* img_in, Image* img_out)
	    { self.applyAH(img_in, img_out); }, "img_in"_a, "img_out"_a);

	c.def("getKernelX",
	      [](const OperatorPsf& self) -> py::array_t<float>
	      {
		      auto arr = self.getKernelX();
		      const auto buf_info =
		          py::buffer_info(arr.data(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr.size()}, {sizeof(float)});
		      return pybind11::array_t<float>(buf_info);
	      });
	c.def("getKernelY",
	      [](const OperatorPsf& self) -> py::array_t<float>
	      {
		      auto arr = self.getKernelY();
		      const auto buf_info =
		          py::buffer_info(arr.data(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr.size()}, {sizeof(float)});
		      return pybind11::array_t<float>(buf_info);
	      });
	c.def("getKernelZ",
	      [](const OperatorPsf& self) -> py::array_t<float>
	      {
		      auto arr = self.getKernelZ();
		      const auto buf_info =
		          py::buffer_info(arr.data(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr.size()}, {sizeof(float)});
		      return pybind11::array_t<float>(buf_info);
	      });
	c.def("getKernelXFlipped",
	      [](const OperatorPsf& self) -> py::array_t<float>
	      {
		      auto arr = self.getKernelXFlipped();
		      const auto buf_info =
		          py::buffer_info(arr.data(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr.size()}, {sizeof(float)});
		      return pybind11::array_t<float>(buf_info);
	      });
	c.def("getKernelYFlipped",
	      [](const OperatorPsf& self) -> py::array_t<float>
	      {
		      auto arr = self.getKernelYFlipped();
		      const auto buf_info =
		          py::buffer_info(arr.data(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr.size()}, {sizeof(float)});
		      return pybind11::array_t<float>(buf_info);
	      });
	c.def("getKernelZFlipped",
	      [](const OperatorPsf& self) -> py::array_t<float>
	      {
		      auto arr = self.getKernelZFlipped();
		      const auto buf_info =
		          py::buffer_info(arr.data(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr.size()}, {sizeof(float)});
		      return pybind11::array_t<float>(buf_info);
	      });
}
}  // namespace yrt
