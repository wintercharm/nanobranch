cmake_minimum_required(VERSION 3.16)
project(nanobranch VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(NANOBRANCH_BUILD_SHARED "Build shared libnanobranch" ON)
option(NANOBRANCH_BUILD_TESTS "Build C99 unit tests" ON)

add_library(nanobranch_static STATIC csrc/nanobranch_core.c)
set_target_properties(nanobranch_static PROPERTIES OUTPUT_NAME nanobranch)
target_include_directories(nanobranch_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(nanobranch_static PRIVATE
    $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-O3 -Wall -Wextra -Werror>
)
if(UNIX)
    target_link_libraries(nanobranch_static PUBLIC m)
endif()

if(NANOBRANCH_BUILD_SHARED)
    add_library(nanobranch_shared SHARED csrc/nanobranch_core.c)
    set_target_properties(nanobranch_shared PROPERTIES OUTPUT_NAME nanobranch)
    target_include_directories(nanobranch_shared PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_options(nanobranch_shared PRIVATE
        $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-O3 -Wall -Wextra -Werror -fPIC>
    )
    if(UNIX)
        target_link_libraries(nanobranch_shared PUBLIC m)
    endif()
endif()

install(FILES include/nanobranch.h DESTINATION include)
install(TARGETS nanobranch_static ARCHIVE DESTINATION lib)
if(NANOBRANCH_BUILD_SHARED)
    install(TARGETS nanobranch_shared LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
endif()

if(NANOBRANCH_BUILD_TESTS)
    enable_testing()
    add_executable(test_nanobranch_core tests/test_core.c)
    target_link_libraries(test_nanobranch_core PRIVATE nanobranch_static)
    target_compile_options(test_nanobranch_core PRIVATE
        $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-O2 -Wall -Wextra -Werror>
    )
    add_test(NAME test_nanobranch_core COMMAND test_nanobranch_core)
endif()
