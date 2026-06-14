cmake_minimum_required(VERSION 3.10)
project(DistanceLib)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build distance.cpp into a shared library (libdistance.so) that Python loads.
add_library(distance SHARED distance.cpp)

set_target_properties(distance PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
