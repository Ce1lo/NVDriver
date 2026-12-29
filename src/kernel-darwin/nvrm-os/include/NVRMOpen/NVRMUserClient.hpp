//
// NVRMUserClient.hpp
// NVRMOpen
//
// Parallel native Vulkan (Mesa NVK) userspace RMAPI bridge inside NVRMOpen.kext.
// Exposes child IOService "NVRM" + "NVRMUserClient" (ctl=0, device=1) without
// modifying NVRMOpenKPI, NVGeForce, or NVMTLDriver.
//

#ifndef nvrm_user_client_hpp
#define nvrm_user_client_hpp

#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>

#include "NVRMOpenInternal.hpp"

// NVRMOpen builds with -DNVRM for OGKM headers; temporarily undefine so the
// IOKit class name registered with OSMetaClass is literally "NVRM".
#pragma push_macro("NVRM")
#ifdef NVRM
#undef NVRM
#endif

class NVRMUserClient;

class NVRM : public IOService {
    OSDeclareDefaultStructors(NVRM);
    typedef IOService super;

private:
    NVRMOpenAdapter *_adapter = nullptr;
    volatile SInt32 _stopped = 0;

public:
    static NVRM *withAdapter(NVRMOpenAdapter *adapter);
    NVRMOpenAdapter *adapter() const { return _adapter; }
    bool isActive() const;
    void markStopping();

    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn newUserClient(task_t owningTask,
                                   void *securityID,
                                   UInt32 type,
                                   OSDictionary *properties,
                                   IOUserClient **handler) APPLE_KEXT_OVERRIDE;
};

struct NVRMHubTokenEntry {
    uint32_t token;
    uint32_t options;
    IOMemoryDescriptor *memory;
};

struct NVRMFilePrivateWrap {
    nv_file_private_t nvfp;
    uint32_t magic;
    NVRMUserClient *owner;
};

class NVRMUserClient : public IOUserClient {
    OSDeclareDefaultStructors(NVRMUserClient);
    typedef IOUserClient super;

public:
    static constexpr uint32_t kMagic = 0x4E564556U; // "NVEV"

private:
    NVRM *_provider = nullptr;
    NVRMOpenAdapter *_adapter = nullptr;
    task_t _owningTask = TASK_NULL;
    NVRMFilePrivateWrap _fpWrap {};
    IOLock *_ioLock = nullptr;
    IOLock *_mapLock = nullptr;

    nv_alloc_mapping_list_node_t *_mapList = nullptr;
    nv_alloc_mapping_list_node_t *_validatedNode = nullptr;
    uint64_t _validatedLen = 0;
    uint64_t _mapGen = 0;

    NVRMHubTokenEntry *_tokens = nullptr;
    uint32_t _tokenCount = 0;
    uint32_t _tokenCap = 0;

    int32_t _clientId = -1;
    int32_t _pid = 0;
    int32_t _boundFd = -1;
    bool _hasBoundFd = false;
    bool _isCtl = false;
    volatile SInt32 _closing = 0;
    volatile SInt32 _eventSeq = 0;

    IOReturn handleEscape(uint32_t cmd, void *buf, uint32_t size);
    void freeMapListLocked();
    void freeTokensLocked();
    bool isGpuBarRange(uint64_t addr, uint64_t len) const;

    static IOReturn sGo(OSObject *target, void *ref, IOExternalMethodArguments *args);
    static IOReturn sEsc(OSObject *target, void *ref, IOExternalMethodArguments *args);
    static IOReturn sGetFd(OSObject *target, void *ref, IOExternalMethodArguments *args);
    static IOReturn sBindFd(OSObject *target, void *ref, IOExternalMethodArguments *args);
    static IOReturn sRetired(OSObject *target, void *ref, IOExternalMethodArguments *args);
    static IOReturn sWaitEvent(OSObject *target, void *ref, IOExternalMethodArguments *args);
    static IOReturn sCaps(OSObject *target, void *ref, IOExternalMethodArguments *args);
    static IOReturn sForgetToken(OSObject *target, void *ref, IOExternalMethodArguments *args);

public:
    virtual bool initWithTask(task_t owningTask,
                              void *securityID,
                              UInt32 type,
                              OSDictionary *properties) APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose() APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch,
                                    OSObject *target,
                                    void *reference) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientMemoryForType(UInt32 type,
                                         IOOptionBits *options,
                                         IOMemoryDescriptor **memory) APPLE_KEXT_OVERRIDE;

    // Helpers invoked by OGKM interface callbacks (nvrm_nv_interface.cpp)
    nv_state_t *nvState() const;
    nv_file_private_t *nvfp() { return &_fpWrap.nvfp; }
    bool isCtl() const { return _isCtl; }
    bool isClosing() const { return __atomic_load_n(&_closing, __ATOMIC_ACQUIRE) != 0; }
    int32_t clientId() const { return _clientId; }
    int32_t pid() const { return _pid; }
    int32_t boundFd() const { return _boundFd; }
    bool hasBoundFd() const { return _hasBoundFd; }

    nv_alloc_mapping_list_node_t **acquireFileVa(bool write);
    void releaseFileVa(bool write);
    void applyValidatedLengthLocked(nv_alloc_mapping_list_node_t *node, uint64_t len);
    void noteValidatedLength(nv_alloc_mapping_list_node_t *node, uint64_t len);
    void postEvent();
};

#pragma pop_macro("NVRM")

#endif
