/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/Logger.hpp"
#include "yrt-pet/utils/Assert.hpp"

namespace yrt
{
std::string getLoggerSectionDescriptor(globals::VerbositySection section)
{
	switch (section)
	{
	case globals::VerbositySection::GENERAL: return "[  GENERAL ]";
	case globals::VerbositySection::ALLOCATION: return "[ALLOCATION]";
	case globals::VerbositySection::FILESYSTEM: return "[FILESYSTEM]";
	case globals::VerbositySection::IMAGE: return "[   IMAGE  ]";
	case globals::VerbositySection::PROJECTOR: return "[ PROJECTOR]";
	case globals::VerbositySection::CORRECTOR: return "[ CORRECTOR]";
	case globals::VerbositySection::OPTIMIZER: return "[ OPTIMIZER]";
	default: return "[  UNKNOWN ]";
	}
}
}  // namespace yrt
