# Dark-PoUW miner (CPU reference + NEON, optional Metal kernel) and tools. Opt-in: -DLLAMA_DARK_POUW=ON

set(DPW_SOURCES dark-pouw.cpp)
if (APPLE AND GGML_METAL)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/dark-pouw.metal DPW_METAL_CONTENT)
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/dark-pouw-metal-src.h "static const char * DPW_METAL_SRC = R\"DPWSRC(${DPW_METAL_CONTENT})DPWSRC\";\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dark-pouw.metal)
    list(APPEND DPW_SOURCES dark-pouw-metal.mm)
    set_source_files_properties(dark-pouw-metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

add_library(dark-pouw STATIC ${DPW_SOURCES})
target_include_directories(dark-pouw PUBLIC . ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(dark-pouw PUBLIC ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(dark-pouw PUBLIC cxx_std_17)
set_target_properties(dark-pouw PROPERTIES POSITION_INDEPENDENT_CODE ON)
if (APPLE AND GGML_METAL)
    target_compile_definitions(dark-pouw PUBLIC DPW_HAVE_METAL)
    target_link_libraries(dark-pouw PUBLIC "-framework Metal" "-framework Foundation")
endif()

add_executable(llama-dark-pouw-test test-dark-pouw.cpp)
target_link_libraries(llama-dark-pouw-test PRIVATE dark-pouw)

add_executable(llama-dark-pouw-test-metal-helpers test-metal-helpers.cpp)
target_link_libraries(llama-dark-pouw-test-metal-helpers PRIVATE dark-pouw)

add_executable(llama-dark-pouw-test-metal-emu test-metal-emu.cpp)
target_link_libraries(llama-dark-pouw-test-metal-emu PRIVATE dark-pouw)
add_executable(llama-dark-pouw-test-metal-emu-256 test-metal-emu.cpp)
target_link_libraries(llama-dark-pouw-test-metal-emu-256 PRIVATE dark-pouw)
target_compile_definitions(llama-dark-pouw-test-metal-emu-256 PRIVATE DPW_NT=256)

add_executable(llama-dark-pouw-bench dark-pouw-bench.cpp)
target_link_libraries(llama-dark-pouw-bench PRIVATE dark-pouw ggml)

add_executable(llama-dark-pouw-test-cmlwe test-cmlwe.cpp)
target_link_libraries(llama-dark-pouw-test-cmlwe PRIVATE dark-pouw)

# dlopen-ed by libllama when LLAMA_MUL_MAT_HOOK_LIB points at it
add_library(dark-pouw-hook MODULE dark-pouw-hook.cpp)
target_include_directories(dark-pouw-hook PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(dark-pouw-hook PRIVATE dark-pouw ggml)
set_target_properties(dark-pouw-hook PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
