/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/Version.hpp"

namespace yrt::version
{

bool VersionStruct::operator==(const VersionStruct& other) const
{
	return major == other.major && minor == other.minor && patch == other.patch;
}

bool VersionStruct::operator>(const VersionStruct& other) const
{
	if (major != other.major)
	{
		return major > other.major;
	}
	if (minor != other.minor)
	{
		return minor > other.minor;
	}
	return patch > other.patch;
}

bool VersionStruct::operator<(const VersionStruct& other) const
{
	if (major != other.major)
	{
		return major < other.major;
	}
	if (minor != other.minor)
	{
		return minor < other.minor;
	}
	return patch < other.patch;
}

bool VersionStruct::operator>=(const VersionStruct& other) const
{
	return !(*this < other);
}

bool VersionStruct::operator<=(const VersionStruct& other) const
{
	return !(*this > other);
}

std::string getVersionString()
{
	return versionString;
}

VersionStruct getVersion()
{
	return decodeVersion(getVersionString());
}

std::string getGitHash()
{
	std::string version = versionString;

	if (!version.ends_with(".dirty"))
	{
		size_t plusPos = version.rfind('+');
		if (plusPos != std::string::npos && plusPos + 1 < version.length())
		{
			return version.substr(plusPos + 1);
		}
	}
	else
	{
		std::string versionNoDirty = version.substr(0, version.length() - 6);
		size_t dashPos = versionNoDirty.rfind('+');
		if (dashPos != std::string::npos &&
		    dashPos + 1 < versionNoDirty.length())
		{
			return versionNoDirty.substr(dashPos + 1);
		}
	}

	return "";
}

bool isDirty()
{
	std::string version = versionString;
	return version.ends_with(".dirty");
}

VersionStruct decodeVersion(const std::string& pr_versionString)
{
	VersionStruct vs;
	vs.major = 0;
	vs.minor = 0;
	vs.patch = 0;
	vs.hash = "";
	vs.isDirty = false;

	std::string version = pr_versionString;

	vs.isDirty = version.ends_with("-dirty");
	if (vs.isDirty)
	{
		version = version.substr(0, version.length() - 6);
	}

	const size_t dashPos = version.rfind('-');
	if (dashPos != std::string::npos && dashPos + 1 < version.length())
	{
		vs.hash = version.substr(dashPos + 1);
		version = version.substr(0, dashPos);
	}

	const size_t firstDot = version.find('.');
	const size_t secondDot = version.find('.', firstDot + 1);

	if (firstDot != std::string::npos)
	{
		vs.major = std::stoi(version.substr(0, firstDot));
	}

	if (secondDot != std::string::npos)
	{
		vs.minor =
		    std::stoi(version.substr(firstDot + 1, secondDot - firstDot - 1));
		vs.patch = std::stoi(version.substr(secondDot + 1));
	}
	else if (firstDot != std::string::npos)
	{
		vs.minor = std::stoi(version.substr(firstDot + 1));
	}

	return vs;
}

std::string encodeVersion(const VersionStruct& vs)
{
	std::string result = std::to_string(vs.major) + "." +
	                     std::to_string(vs.minor) + "." +
	                     std::to_string(vs.patch);
	if (!vs.hash.empty())
	{
		result += "-" + vs.hash;
	}
	if (vs.isDirty)
	{
		result += "-dirty";
	}
	return result;
}

SimpleVersionStruct decodeVersionSimple(const std::string& pr_versionString)
{
	SimpleVersionStruct vs;
	vs.major = 0;
	vs.minor = 0;

	std::string version = pr_versionString;

	const size_t dotPos = version.find('.');
	if (dotPos != std::string::npos)
	{
		vs.major = std::stoi(version.substr(0, dotPos));
		vs.minor = std::stoi(version.substr(dotPos + 1));
	}

	return vs;
}

std::string encodeVersionSimple(const SimpleVersionStruct& vs)
{
	return std::to_string(vs.major) + "." + std::to_string(vs.minor);
}

bool SimpleVersionStruct::operator==(const SimpleVersionStruct& other) const
{
	return major == other.major && minor == other.minor;
}

bool SimpleVersionStruct::operator>(const SimpleVersionStruct& other) const
{
	if (major != other.major)
	{
		return major > other.major;
	}
	return minor > other.minor;
}

bool SimpleVersionStruct::operator<(const SimpleVersionStruct& other) const
{
	if (major != other.major)
	{
		return major < other.major;
	}
	return minor < other.minor;
}

bool SimpleVersionStruct::operator>=(const SimpleVersionStruct& other) const
{
	return !(*this < other);
}

bool SimpleVersionStruct::operator<=(const SimpleVersionStruct& other) const
{
	return !(*this > other);
}

void printVersion()
{
	std::cout << versionString << std::endl;
}


}  // namespace yrt::version
