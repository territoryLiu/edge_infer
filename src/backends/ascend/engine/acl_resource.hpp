#include "acl/acl.h" 
#include "AclLiteResource.h"
#include "compatibility/unified_status.hpp"

namespace
{
    static bool g_acl_inited = false;
    static AclLiteResource g_acl_resource;
} 

inline UnifiedStatus InitGlobalAcl()
{
    static bool initialized = false;
    static UnifiedStatus init_result = UnifiedStatus::ASCEND_INIT_FAILED;

    if (!initialized)
    {
        if (!g_acl_inited)
        {
            if (g_acl_resource.Init() == ACLLITE_OK)
            {
                g_acl_inited = true;
                initialized = true;
                init_result = UnifiedStatus::SUCCESS;
            }
        }
    }
    return init_result;
}

inline void ReleaseGlobalAcl()
{
    if (g_acl_inited)
    {
        g_acl_resource.Release();
        g_acl_inited = false;
    }
}

