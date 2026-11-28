cmake_minimum_required(VERSION 3.22.1)
project(romcloud_emu_adrenotools C CXX)

# libadrenotools (BSD-2, sous-module, comme dans romcloud-native) : pilote Vulkan choisi par l'utilisateur
# (Turnip) placé sous le chargeur Vulkan d'Android, qui fournit alors surface et chaîne d'images. Le
# moteur (Rust) ouvre libadrenotools.so par dlopen ; ses relais (main_hook, hook_impl…) sont chargés par
# elle depuis le dossier des bibliothèques de l'application.
set(BUILD_SHARED_LIBS ON)
add_subdirectory(../../../third_party/libadrenotools adrenotools)
