/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 *
 * yrtpet_make_sinogram
 *
 * Bins list-mode data into a single Sinogram3D file (SINO format).
 * The time window is controlled by the plugin's time_start / time_stop
 * options (or equivalent plugin-specific arguments) so that this tool
 * stays stateless with respect to framing — call it once per frame.
 *
 * Sinogram geometry is controlled by --num_phi, --num_r, --span, and
 * --max_ring_diff; all other parameters (scanner radius, axial FOV,
 * ring count) come from the scanner JSON.
 */

#include "../PluginOptionsHelper.hpp"
#include "yrt-pet/datastruct/IO.hpp"
#include "yrt-pet/datastruct/projection/ListMode.hpp"
#include "yrt-pet/datastruct/projection/Sinogram3D.hpp"
#include "yrt-pet/datastruct/projection/SinogramConverter.hpp"
#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Globals.hpp"

#include <iostream>

using namespace yrt;

int main(int argc, char** argv)
{
	try
	{
		io::ArgumentRegistry registry{};

		const std::string coreGroup = '0' + std::string(". Core");
		const std::string inputGroup = '1' + std::string(". Input");
		const std::string outputGroup = '2' + std::string(". Output");
		const std::string sinoGroup = '3' + std::string(". Sinogram geometry");

		// ---- Core ----
		registry.registerArgument("scanner", "Scanner parameters file", true,
		                          io::TypeOfArgument::STRING, "", coreGroup,
		                          "s");
		registry.registerArgument(
		    "num_threads",
		    "Number of threads to use (-1 = all available, default: -1)", false,
		    io::TypeOfArgument::INT, -1, coreGroup);

		// ---- Input ----
		registry.registerArgument(
		    "input", "Input list-mode file (or file list)", true,
		    io::TypeOfArgument::STRING, "", inputGroup, "i");
		registry.registerArgument(
		    "format",
		    "Input format.  Possible values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYLISTMODES),
		    true, io::TypeOfArgument::STRING, "", inputGroup, "f");

		// ---- Output ----
		registry.registerArgument("out", "Output .sino file path.", true,
		                          io::TypeOfArgument::STRING, "", outputGroup,
		                          "o");

		// ---- Sinogram geometry ----
		registry.registerArgument(
		    "num_phi", "Number of view-angle bins over [0, pi) (default: 200)",
		    false, io::TypeOfArgument::INT, 200, sinoGroup);
		registry.registerArgument(
		    "num_r", "Number of radial-offset bins over (-R, R) (default: 200)",
		    false, io::TypeOfArgument::INT, 200, sinoGroup);
		registry.registerArgument(
		    "span",
		    "Axial compression span (default: 11).  span=1 = no compression.",
		    false, io::TypeOfArgument::INT, 11, sinoGroup);
		registry.registerArgument(
		    "max_ring_diff",
		    "Maximum ring difference included "
		    "(default: -1 = numRings-1 = all planes; 0 = direct planes only).",
		    false, io::TypeOfArgument::INT, -1, sinoGroup);

		plugin::addOptionsFromPlugins(registry,
		                              plugin::InputFormatsChoice::ALL);

		io::ArgumentReader config{
		    registry,
		    "Bin list-mode data into a Sinogram3D file (SINO format) "
		    "compatible with the YRT-PET projector and corrector pipeline.\n"
		    "Use the plugin's time_start / time_stop options to restrict the "
		    "time window; call once per frame for dynamic studies."};

		if (!config.loadFromCommandLine(argc, argv))
			return 0;
		if (!config.validate())
		{
			std::cerr << "Invalid configuration.\n";
			return -1;
		}

		// ---- Read arguments ----
		const auto scanner_fname = config.getValue<std::string>("scanner");
		const auto input_fname = config.getValue<std::string>("input");
		const auto input_format = config.getValue<std::string>("format");
		const auto out_fname = config.getValue<std::string>("out");
		const int numThreadsArg = config.getValue<int>("num_threads");
		const int numPhiArg = config.getValue<int>("num_phi");
		const int numRArg = config.getValue<int>("num_r");
		const int spanArg = config.getValue<int>("span");
		const int maxRingDiffArg = config.getValue<int>("max_ring_diff");

		ASSERT_MSG(numPhiArg > 0, "num_phi must be strictly positive");
		ASSERT_MSG(numRArg > 0, "num_r must be strictly positive");
		ASSERT_MSG(spanArg > 0, "span must be strictly positive");
		ASSERT_MSG(maxRingDiffArg >= -1,
		           "max_ring_diff must be >= -1 (-1 = scanner maximum)");

		globals::setNumThreads(numThreadsArg);

		// ---- Scanner ----
		std::cout << "Initializing scanner..." << std::endl;
		auto scanner = std::make_unique<Scanner>(scanner_fname);

		// ---- Sinogram parameters ----
		const size_t resolvedMaxRingDiff =
		    (maxRingDiffArg < 0) ? scanner->numRings - 1 :
		                           static_cast<size_t>(maxRingDiffArg);
		const SinogramParams params = SinogramParams::fromScanner(
		    *scanner, static_cast<size_t>(numPhiArg),
		    static_cast<size_t>(numRArg), static_cast<size_t>(spanArg),
		    resolvedMaxRingDiff);

		std::cout << "Sinogram geometry:\n"
		          << "  numPhi=" << params.numPhi << "  numR=" << params.numR
		          << "  numZ=" << params.numZ << "  span=" << params.span
		          << "  maxRingDiff=" << params.maxRingDiff << "\n"
		          << "  Size: "
		          << params.numTOF * params.numZ * params.numPhi * params.numR *
		                 sizeof(float) / 1024
		          << " KB\n";

		// ---- Load list-mode data ----
		std::cout << "Reading list-mode data..." << std::endl;
		std::unique_ptr<ProjectionData> dataInput = io::openProjectionData(
		    input_fname, input_format, *scanner, config.getAllArguments());

		auto* lm = dynamic_cast<ListMode*>(dataInput.get());
		ASSERT_MSG(lm != nullptr,
		           "Input does not appear to be list-mode data.");

		const size_t numEvents = lm->count();
		ASSERT_MSG(numEvents > 0, "No events loaded.  Check the input file and "
		                          "time_start / time_stop arguments.");
		std::cout << "Events loaded: " << numEvents << std::endl;

		// ---- Allocate and bin ----
		Sinogram3DOwned sino(*scanner, params);
		sino.allocate();

		std::cout << "Binning " << numEvents << " events..." << std::endl;
		sino::fillFromListMode(sino, *lm, numThreadsArg);

		// ---- Write ----
		sino.writeToFile(out_fname);
		std::cout << "Wrote " << out_fname << "\nDone.\n";
		return 0;
	}
	catch (const std::exception& e)
	{
		util::printExceptionMessage(e);
		return -1;
	}
}
