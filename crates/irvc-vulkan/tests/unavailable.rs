//! Backend-unavailable contract: construction fails with an explicit `Backend` error.

use irvc_core::Error;
use irvc_vulkan::VulkanBackend;

#[test]
fn vulkan_backend_new_without_icd_is_backend_error() {
    // SAFETY: this integration test binary holds a single test; the environment is set
    // before any Vulkan loader call happens in this process.
    unsafe {
        std::env::set_var("VK_DRIVER_FILES", "/nonexistent/irvc-no-icd.json");
        std::env::set_var("VK_ICD_FILENAMES", "/nonexistent/irvc-no-icd.json");
    }
    let err = VulkanBackend::new()
        .err()
        .expect("VulkanBackend::new must fail when no Vulkan driver is available");
    match &err {
        Error::Backend(msg) => {
            assert!(
                msg.contains("vulkan"),
                "backend error must name the vulkan failure, got `{msg}`"
            );
        }
        other => panic!("expected Error::Backend, got {other:?}"),
    }
}
