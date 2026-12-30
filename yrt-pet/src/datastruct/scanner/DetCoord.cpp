/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/scanner/DetCoord.hpp"

#include "yrt-pet/utils/Array.hpp"
#include <memory>

#include <fstream>

namespace yrt
{

DetCoord::DetCoord() = default;

DetCoordOwned::DetCoordOwned() : DetCoord()
{
	mp_Xpos = std::make_unique<Array1DOwned<float>>();
	mp_Ypos = std::make_unique<Array1DOwned<float>>();
	mp_Zpos = std::make_unique<Array1DOwned<float>>();
	mp_Xorient = std::make_unique<Array1DOwned<float>>();
	mp_Yorient = std::make_unique<Array1DOwned<float>>();
	mp_Zorient = std::make_unique<Array1DOwned<float>>();
}
DetCoordOwned::DetCoordOwned(const std::string& filename,
                             const std::string& mask_fname)
    : DetCoordOwned()
{
	readFromFile(filename, mask_fname);
}

DetCoordAlias::DetCoordAlias() : DetCoord()
{
	mp_Xpos = std::make_unique<Array1DAlias<float>>();
	mp_Ypos = std::make_unique<Array1DAlias<float>>();
	mp_Zpos = std::make_unique<Array1DAlias<float>>();
	mp_Xorient = std::make_unique<Array1DAlias<float>>();
	mp_Yorient = std::make_unique<Array1DAlias<float>>();
	mp_Zorient = std::make_unique<Array1DAlias<float>>();
}


void DetCoordOwned::allocate(size_t numDets)
{
	reinterpret_cast<Array1DOwned<float>*>(mp_Xpos.get())->allocate(numDets);
	reinterpret_cast<Array1DOwned<float>*>(mp_Ypos.get())->allocate(numDets);
	reinterpret_cast<Array1DOwned<float>*>(mp_Zpos.get())->allocate(numDets);
	reinterpret_cast<Array1DOwned<float>*>(mp_Xorient.get())->allocate(numDets);
	reinterpret_cast<Array1DOwned<float>*>(mp_Yorient.get())->allocate(numDets);
	reinterpret_cast<Array1DOwned<float>*>(mp_Zorient.get())->allocate(numDets);
}

void DetCoord::writeToFile(const std::string& detCoord_fname) const
{
	std::ofstream file;
	file.open(detCoord_fname.c_str(), std::ios::binary | std::ios::out);
	if (!file.is_open())
	{
		throw std::runtime_error("Error in opening of file " + detCoord_fname +
		                         ".");
	}
	for (size_t j = 0; j < getNumDets(); j++)
	{
		file.write(reinterpret_cast<char*>(&(*mp_Xpos)[j]), sizeof(float));
		file.write(reinterpret_cast<char*>(&(*mp_Ypos)[j]), sizeof(float));
		file.write(reinterpret_cast<char*>(&(*mp_Zpos)[j]), sizeof(float));

		file.write(reinterpret_cast<char*>(&(*mp_Xorient)[j]), sizeof(float));
		file.write(reinterpret_cast<char*>(&(*mp_Yorient)[j]), sizeof(float));
		file.write(reinterpret_cast<char*>(&(*mp_Zorient)[j]), sizeof(float));
	}
}

void DetCoordOwned::readFromFile(const std::string& filename,
                                 const std::string& mask_fname)
{
	// File format:
	// <float><float><float><float><float><float>
	// <float><float><float><float><float><float>
	// <float><float><float><float><float><float>
	// ...
	std::ifstream fin(filename.c_str(), std::ios::in | std::ios::binary);
	if (!fin.good())
	{
		throw std::runtime_error("Error reading input file " + filename);
	}

	// first check that file has the right size:
	fin.seekg(0, std::ios::end);
	size_t end = fin.tellg();
	fin.seekg(0, std::ios::beg);
	size_t begin = fin.tellg();
	size_t fileSize = end - begin;

	size_t numElem = fileSize / sizeof(float);

	if (fileSize <= 0 || fileSize % sizeof(float) != 0 || numElem % 6 != 0)
	{
		throw std::logic_error("Error: Input file has incorrect size");
	}

	size_t numDets = numElem / 6;
	allocate(numDets);

	auto buff = std::make_unique<float[]>(numElem);

	fin.read(reinterpret_cast<char*>(buff.get()), numElem * sizeof(float));

	// Get raw pointers
	float* xPos_ptr = mp_Xpos->getRawPointer();
	float* yPos_ptr = mp_Ypos->getRawPointer();
	float* zPos_ptr = mp_Zpos->getRawPointer();
	float* xOrient_ptr = mp_Xorient->getRawPointer();
	float* yOrient_ptr = mp_Yorient->getRawPointer();
	float* zOrient_ptr = mp_Zorient->getRawPointer();
	const float* buff_ptr = buff.get();

	util::parallelForChunked(numDets, globals::getNumThreads(),
	                         [xPos_ptr, yPos_ptr, zPos_ptr, xOrient_ptr,
	                          yOrient_ptr, zOrient_ptr,
	                          buff_ptr](size_t i, size_t /*tid*/)
	                         {
		                         xPos_ptr[i] = buff_ptr[6 * i + 0];
		                         yPos_ptr[i] = buff_ptr[6 * i + 1];
		                         zPos_ptr[i] = buff_ptr[6 * i + 2];
		                         xOrient_ptr[i] = buff_ptr[6 * i + 3];
		                         yOrient_ptr[i] = buff_ptr[6 * i + 4];
		                         zOrient_ptr[i] = buff_ptr[6 * i + 5];
	                         });

	fin.close();

	// Read mask
	if (!mask_fname.empty())
	{
		addMask(mask_fname);
	}
}

void DetCoordAlias::bind(DetCoord* p_detCoord)
{
	bind(p_detCoord->getXposArrayRef(), p_detCoord->getYposArrayRef(),
	     p_detCoord->getZposArrayRef(), p_detCoord->getXorientArrayRef(),
	     p_detCoord->getYorientArrayRef(), p_detCoord->getZorientArrayRef());
}

void DetCoordAlias::bind(Array1DBase<float>* p_Xpos, Array1DBase<float>* p_Ypos,
                         Array1DBase<float>* p_Zpos,
                         Array1DBase<float>* p_Xorient,
                         Array1DBase<float>* p_Yorient,
                         Array1DBase<float>* p_Zorient)
{
	bool isNotNull = true;

	static_cast<Array1DAlias<float>*>(mp_Xpos.get())->bind(*p_Xpos);
	static_cast<Array1DAlias<float>*>(mp_Ypos.get())->bind(*p_Ypos);
	static_cast<Array1DAlias<float>*>(mp_Zpos.get())->bind(*p_Zpos);
	static_cast<Array1DAlias<float>*>(mp_Xorient.get())->bind(*p_Xorient);
	static_cast<Array1DAlias<float>*>(mp_Yorient.get())->bind(*p_Yorient);
	static_cast<Array1DAlias<float>*>(mp_Zorient.get())->bind(*p_Zorient);

	isNotNull &= (mp_Xpos->getRawPointer() != nullptr);
	isNotNull &= (mp_Ypos->getRawPointer() != nullptr);
	isNotNull &= (mp_Zpos->getRawPointer() != nullptr);
	isNotNull &= (mp_Xorient->getRawPointer() != nullptr);
	isNotNull &= (mp_Yorient->getRawPointer() != nullptr);
	isNotNull &= (mp_Zorient->getRawPointer() != nullptr);

	if (!isNotNull)
	{
		throw std::runtime_error(
		    "An error occured during the binding of the DetCoord");
	}
}

// GETTERS AND SETTERS
float DetCoord::getXpos(det_id_t detID) const
{
	return (*mp_Xpos)[detID];
}
float DetCoord::getYpos(det_id_t detID) const
{
	return (*mp_Ypos)[detID];
}
float DetCoord::getZpos(det_id_t detID) const
{
	return (*mp_Zpos)[detID];
}
float DetCoord::getXorient(det_id_t detID) const
{
	return (*mp_Xorient)[detID];
}
float DetCoord::getYorient(det_id_t detID) const
{
	return (*mp_Yorient)[detID];
}
float DetCoord::getZorient(det_id_t detID) const
{
	return (*mp_Zorient)[detID];
}

void DetCoord::setXpos(det_id_t detID, float f)
{
	(*mp_Xpos)[detID] = f;
}
void DetCoord::setYpos(det_id_t detID, float f)
{
	(*mp_Ypos)[detID] = f;
}
void DetCoord::setZpos(det_id_t detID, float f)
{
	(*mp_Zpos)[detID] = f;
}
void DetCoord::setXorient(det_id_t detID, float f)
{
	(*mp_Xorient)[detID] = f;
}
void DetCoord::setYorient(det_id_t detID, float f)
{
	(*mp_Yorient)[detID] = f;
}
void DetCoord::setZorient(det_id_t detID, float f)
{
	(*mp_Zorient)[detID] = f;
}

Array1DBase<float>* DetCoord::getXposArrayRef() const
{
	return (mp_Xpos.get());
}

Array1DBase<float>* DetCoord::getYposArrayRef() const
{
	return (mp_Ypos.get());
}

Array1DBase<float>* DetCoord::getZposArrayRef() const
{
	return (mp_Zpos.get());
}

Array1DBase<float>* DetCoord::getXorientArrayRef() const
{
	return (mp_Xorient.get());
}

Array1DBase<float>* DetCoord::getYorientArrayRef() const
{
	return (mp_Yorient.get());
}

Array1DBase<float>* DetCoord::getZorientArrayRef() const
{
	return (mp_Zorient.get());
}

size_t DetCoord::getNumDets() const
{
	return this->mp_Xpos->getSize(0);
}

}  // namespace yrt
