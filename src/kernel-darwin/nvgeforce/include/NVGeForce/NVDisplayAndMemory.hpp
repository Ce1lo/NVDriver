//
// NVDisplayAndMemory.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvdisplay_and_memory_hpp
#define nvgeforce_nvdisplay_and_memory_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>

#include "ioaccel_abi/ioaccel_family2.hpp"
#include "NVRMOpen/NVRMOpenKPI.h"

class NVAccelerator;

class NVDisplayMachine : public IOAccelDisplayMachine {
    OSDeclareDefaultStructors(NVDisplayMachine)
    typedef IOAccelDisplayMachine super;

private:
    NVAccelerator *_accel = nullptr;

public:
    static NVDisplayMachine *withAccelerator(NVAccelerator *accel);

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual void displayModeWillChange() APPLE_KEXT_OVERRIDE;
    virtual void displayModeDidChange() APPLE_KEXT_OVERRIDE;
};

class NVDisplayPipe : public IOAccelDisplayPipe {
    OSDeclareDefaultStructors(NVDisplayPipe)
    typedef IOAccelDisplayPipe super;

private:
    NVAccelerator *_accel     = nullptr;
    IOFramebuffer *_fb        = nullptr;
    uint32_t       _pipeIndex = 0;

    IOReturn executeTransaction(IOAccelDisplayPipeTransaction2 *txn, bool commit);

public:
    static NVDisplayPipe *withAccelerator(NVAccelerator *accel, IOFramebuffer *fb, uint32_t pipeIndex);

    virtual void     free() APPLE_KEXT_OVERRIDE;
    virtual bool     initFramebufferResource(unsigned int width, IOAccelResource2 *res) APPLE_KEXT_OVERRIDE;
    virtual IOReturn validateTransaction(IOAccelDisplayPipeTransaction2 *txn) APPLE_KEXT_OVERRIDE;
    virtual IOReturn performTransaction(IOAccelDisplayPipeTransaction2 *txn) APPLE_KEXT_OVERRIDE;
    virtual bool     isTransactionComplete(IOAccelDisplayPipeTransaction2 *txn) APPLE_KEXT_OVERRIDE;
    virtual IOReturn submitTransaction(IOAccelDisplayPipeTransaction2 *txn) APPLE_KEXT_OVERRIDE;
};

class NVShared : public IOAccelShared2 {
    OSDeclareDefaultStructors(NVShared)
    typedef IOAccelShared2 super;

private:
    NVAccelerator *_accel = nullptr;

public:
    static NVShared *withAccelerator(NVAccelerator *accel);
    virtual void free() APPLE_KEXT_OVERRIDE;
};

struct NVVaFreeNode {
    uint64_t      base;
    uint64_t      size;
    NVVaFreeNode *next;
};

class NVTask : public IOAccelTask {
    OSDeclareDefaultStructors(NVTask)
    typedef IOAccelTask super;

private:
    static constexpr uint64_t kGpuVaStart = 0x0000000100000000ULL;
    static constexpr uint64_t kGpuVaLimit = 0x0001FFFF00000000ULL;

    NVAccelerator     *_accel        = nullptr;
    NVRMVASpaceHandle *_rmVaspace    = nullptr;
    uint64_t           _stampGpuVa   = 0;
    IOLock            *_vaLock       = nullptr;
    NVVaFreeNode      *_freeHead     = nullptr;
    uint64_t           _nextGpuVa    = kGpuVaStart;
    bool               _isKernelTask = false;

public:
    static NVTask *withAccelerator(NVAccelerator *accel, bool isKernel);

    NVRMVASpaceHandle *getRmVASpace() const { return _rmVaspace; }
    uint64_t           getStampBaseGpuVa() const { return _stampGpuVa; }
    uint64_t           allocGpuVaRange(uint64_t sizeBytes, uint64_t alignBytes);
    void               freeGpuVaRange(uint64_t base, uint64_t sizeBytes);

    virtual void     free() APPLE_KEXT_OVERRIDE;
    virtual uint64_t allocate(const IOAccelMemoryMap *map) APPLE_KEXT_OVERRIDE;
    virtual void     deallocate(const IOAccelMemoryMap *map, unsigned long long gpuVa) APPLE_KEXT_OVERRIDE;
};

class NVResource : public IOAccelResource2 {
    OSDeclareDefaultStructors(NVResource)
    typedef IOAccelResource2 super;

private:
    NVAccelerator      *_accel          = nullptr;
    NVRMMemoryHandle   *_rmMem          = nullptr;
    NVRMMemoryDesc      _rmMemDesc      = {};
    IOMemoryDescriptor *_apertureDesc   = nullptr;
    uint32_t            _width          = 0;
    uint32_t            _height         = 0;
    uint32_t            _pitch          = 0;

public:
    static NVResource *withAccelerator(NVAccelerator *accel);

    NVRMMemoryHandle *getRmMemory() const { return _rmMem; }
    uint32_t          getWidth() const    { return _width; }
    uint32_t          getHeight() const   { return _height; }
    uint32_t          getPitch() const    { return _pitch; }
    IOReturn          allocVramBacking(uint64_t sizeBytes, uint32_t width, uint32_t height, uint32_t pitch);
    bool              extractPhysicalPages(uint64_t **outPages, uint32_t *outPageCount) const;

    virtual void                free() APPLE_KEXT_OVERRIDE;
    virtual void                rebuildPagingBuffer() APPLE_KEXT_OVERRIDE;
    virtual uint64_t            getLevelOffset(unsigned char face, unsigned char level, int *outPitch) APPLE_KEXT_OVERRIDE;
    virtual uint64_t            getBackingLevelOffset(unsigned char face, unsigned char level, int *outPitch) APPLE_KEXT_OVERRIDE;
    virtual void                calculateIOSurfaceDeviceCacheVRAMBytes(unsigned long long *outVram, unsigned long long *outCache) APPLE_KEXT_OVERRIDE;
    virtual IOReturn            addToAperture() APPLE_KEXT_OVERRIDE;
    virtual void                removeFromAperture() APPLE_KEXT_OVERRIDE;
    virtual IOMemoryDescriptor *getApertureMemoryDescriptor(unsigned long long *outOffset) APPLE_KEXT_OVERRIDE;
};

class NVSysMemory : public IOAccelSysMemory {
    OSDeclareDefaultStructors(NVSysMemory)
    typedef IOAccelSysMemory super;

private:
    NVAccelerator *_accel = nullptr;

public:
    static NVSysMemory *withAccelerator(NVAccelerator *accel);
    virtual void free() APPLE_KEXT_OVERRIDE;
};

class NVVidMemory : public IOAccelVidMemory {
    OSDeclareDefaultStructors(NVVidMemory)
    typedef IOAccelVidMemory super;

private:
    NVAccelerator    *_accel     = nullptr;
    NVRMMemoryHandle *_rmMem     = nullptr;
    NVRMMemoryDesc    _rmMemDesc = {};

public:
    static NVVidMemory *withAccelerator(NVAccelerator *accel);

    NVRMMemoryHandle *getRmMemory() const { return _rmMem; }

    virtual void     free() APPLE_KEXT_OVERRIDE;
    virtual uint64_t getPhysicalSegment(unsigned long long offset, unsigned long long *outLen) APPLE_KEXT_OVERRIDE;
    virtual bool     allocPhysical() APPLE_KEXT_OVERRIDE;
    virtual void     deallocPhysical() APPLE_KEXT_OVERRIDE;
};

class NVMemoryMap : public IOAccelMemoryMap {
    OSDeclareDefaultStructors(NVMemoryMap)
    typedef IOAccelMemoryMap super;

private:
    NVAccelerator     *_accel        = nullptr;
    NVRMMemoryHandle  *_rmMem        = nullptr;
    NVRMMemoryHandle  *_boundVidMem  = nullptr;
    NVRMVASpaceHandle *_boundVaspace = nullptr;
    uint64_t           _mappedGpuVa  = 0;

public:
    static NVMemoryMap *withAccelerator(NVAccelerator *accel);

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool commitIntoGPUPageTable() APPLE_KEXT_OVERRIDE;
    virtual void releaseFromGPUPageTable() APPLE_KEXT_OVERRIDE;
    virtual void updateGPUPageTable() APPLE_KEXT_OVERRIDE;
};

class NVVideoContext : public IOAccelVideoContext2 {
    OSDeclareDefaultStructors(NVVideoContext)
    typedef IOAccelVideoContext2 super;

private:
    NVAccelerator *_accel = nullptr;

public:
    static NVVideoContext *withAccelerator(NVAccelerator *accel);
    virtual void free() APPLE_KEXT_OVERRIDE;
};

#endif
