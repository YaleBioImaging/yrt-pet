/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorPsfDevice.cuh"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{

void py_setup_operatorpsfdevice(py::module& m)
{
	auto c = py::class_<OperatorPsfDevice, OperatorPsf>(m, "OperatorPsfDevice");
	c.def(py::init<>());
	c.def(py::init<const std::string&>());
	c.def_static("createGaussianFromFWHM",
	             &OperatorPsfDevice::createGaussianFromFWHM, "fwhm_x"_a,
	             "fwhm_y"_a, "fwhm_z"_a, "vx"_a, "vy"_a, "vz"_a,
	             "kernel_size_x"_a = nullptr, "kernel_size_y"_a = nullptr,
	             "kernel_size_z"_a = nullptr);
	c.def_static("createGaussianFromSigma",
	             &OperatorPsfDevice::createGaussianFromSigma, "sigma_x"_a,
	             "sigma_y"_a, "sigma_z"_a, "vx"_a, "vy"_a, "vz"_a,
	             "kernel_size_x"_a = nullptr, "kernel_size_y"_a = nullptr,
	             "kernel_size_z"_a = nullptr);

	c.def_static(
	    "createGaussianFromFWHM",
	    [](float fwhmX, float fwhmY, float fwhmZ, float vx, float vy, float vz)
	    {
		    return OperatorPsfDevice::createGaussianFromFWHM(
		        fwhmX, fwhmY, fwhmZ, vx, vy, vz, nullptr, nullptr, nullptr);
	    },
	    "fwhm_x"_a, "fwhm_y"_a, "fwhm_z"_a, "vx"_a, "vy"_a, "vz"_a);
	c.def_static(
	    "createGaussianFromSigma",
	    [](float sigmaX, float sigmaY, float sigmaZ, float vx, float vy,
	       float vz)
	    {
		    return OperatorPsfDevice::createGaussianFromSigma(
		        sigmaX, sigmaY, sigmaZ, vx, vy, vz, nullptr, nullptr, nullptr);
	    },
	    "sigma_x"_a, "sigma_y"_a, "sigma_z"_a, "vx"_a, "vy"_a, "vz"_a);

	c.def("convolve",
	      static_cast<void (OperatorPsfDevice::*)(
	          const Image* in, Image* out, const std::vector<float>& kernelX,
	          const std::vector<float>& kernelY,
	          const std::vector<float>& kernelZ) const>(
	          &OperatorPsfDevice::convolve));
	c.def("convolve",
	      [](const OperatorPsfDevice& self, const ImageDevice& inputImageDevice,
	         ImageDevice& outputImageDevice, const std::vector<float>& kernelX,
	         const std::vector<float>& kernelY,
	         const std::vector<float>& kernelZ)
	      {
		      self.convolve(inputImageDevice, outputImageDevice, kernelX,
		                    kernelY, kernelZ, true);
	      });
	c.def(
	    "applyA",
	    [](OperatorPsfDevice& self, const Image* img_in, Image* img_out)
	    { self.applyA(img_in, img_out); }, py::arg("img_in"),
	    py::arg("img_out"));
	c.def(
	    "applyAH",
	    [](OperatorPsfDevice& self, const Image* img_in, Image* img_out)
	    { self.applyAH(img_in, img_out); }, py::arg("img_in"),
	    py::arg("img_out"));
	c.def(
	    "applyA",
	    [](OperatorPsfDevice& self, const ImageDevice* img_in,
	       ImageDevice* img_out) { self.applyA(img_in, img_out); },
	    py::arg("img_in"), py::arg("img_out"));
	c.def(
	    "applyAH",
	    [](OperatorPsfDevice& self, const ImageDevice* img_in,
	       ImageDevice* img_out) { self.applyAH(img_in, img_out); },
	    py::arg("img_in"), py::arg("img_out"));
}
}  // namespace yrt
