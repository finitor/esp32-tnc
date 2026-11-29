cmake_minimum_required(VERSION 3.16)

# Standalone ESP-IDF project for the ESP32-S3 Solo TNC.
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/components")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(esp32-tnc)
