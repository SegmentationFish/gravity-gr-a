cmake_minimum_required(VERSION 3.16)
project(gra_vk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED VULKAN_SDK)
    set(VULKAN_SDK "D:/VulkanSDK/1.4.357.0")
endif()

find_package(Vulkan REQUIRED)

set(SHADER_NAMES nbody render)
set(SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})

set(SPV_FILES "")
foreach(s ${SHADER_NAMES})
    set(SPV ${SHADER_OUT}/${s}.spv)
    add_custom_command(
        OUTPUT ${SPV}
        COMMAND ${VULKAN_SDK}/Bin/glslc.exe -O --target-env=vulkan1.1
                ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${s}.comp -o ${SPV}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${s}.comp
        COMMENT "glslc ${s}.comp"
    )
    list(APPEND SPV_FILES ${SPV})
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV_FILES})

add_executable(gra_vk_cli src/main.cpp src/gra_vk.cpp)
add_dependencies(gra_vk_cli shaders)
target_include_directories(gra_vk_cli PRIVATE src)
target_link_libraries(gra_vk_cli PRIVATE Vulkan::Vulkan)
