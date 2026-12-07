import java.util.Properties

// RomCloud Emu : application Android. Le moteur (core/, Rust : recompilateur et matériel de chaque
// console) est compilé pour ARM64 par cargo avant chaque construction et livré dans l'APK.
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// Même clé de signature que les autres applications RomCloud.
val keystoreProps = Properties().apply {
    val file = rootProject.file("keystore.properties")
    if (file.exists()) file.inputStream().use { load(it) }
}
fun signingValue(env: String, prop: String): String? =
    System.getenv(env)?.takeIf { it.isNotBlank() } ?: keystoreProps.getProperty(prop)

val releaseStoreFile = signingValue("ROMCLOUD_KEYSTORE_FILE", "storeFile")

android {
    namespace = "com.romcloud.emu"
    compileSdk {
        version = release(37) { minorApiLevel = 1 }
    }
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "com.romcloud.emu"
        minSdk = 26
        targetSdk = 36
        versionCode = System.getenv("ROMCLOUD_VERSION_CODE")?.toIntOrNull() ?: 1
        versionName = System.getenv("ROMCLOUD_VERSION_NAME")?.takeIf { it.isNotBlank() } ?: "0.1.0-dev"
        // Le moteur recompile pour l'ARM64.
        ndk { abiFilters += "arm64-v8a" }
    }

    // libadrenotools (pilote Vulkan fourni : Turnip), voir src/main/cpp/CMakeLists.txt.
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    // Bibliothèques extraites de l'APK (nativeLibraryDir) : libadrenotools y charge ses relais.
    packaging { jniLibs.useLegacyPackaging = true }

    signingConfigs {
        if (releaseStoreFile != null) {
            create("release") {
                storeFile = rootProject.file(releaseStoreFile)
                storePassword = signingValue("ROMCLOUD_KEYSTORE_PASSWORD", "storePassword")
                keyAlias = signingValue("ROMCLOUD_KEY_ALIAS", "keyAlias")
                keyPassword = signingValue("ROMCLOUD_KEY_PASSWORD", "keyPassword")
            }
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
        }
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
    }
}

// Moteur (Rust) compilé pour ARM64 Android : libromcloud_emu.so, ajoutée aux bibliothèques natives.
// Il faut Rust (cargo) avec la cible aarch64-linux-android (rustup target add aarch64-linux-android).
val coreDir = rootProject.file("core")
val coreLibs = layout.buildDirectory.dir("generated/coreLibs")
val buildCore = tasks.register<Exec>("buildCore") {
    description = "Compile le moteur pour ARM64 Android"
    val windows = System.getProperty("os.name").lowercase().contains("windows")
    val cargo = listOf(System.getenv("CARGO"), System.getProperty("user.home") + "/.cargo/bin/cargo" + if (windows) ".exe" else "")
        .firstOrNull { it != null && file(it).exists() } ?: "cargo"
    val ndkDir = androidComponents.sdkComponents.ndkDirectory
    val host = if (windows) "windows-x86_64" else if (System.getProperty("os.name").lowercase().contains("mac")) "darwin-x86_64" else "linux-x86_64"
    val linkerPath = "toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android26-clang" + if (windows) ".cmd" else ""
    inputs.dir(coreDir.resolve("src"))
    inputs.file(coreDir.resolve("Cargo.toml"))
    outputs.dir(coreLibs)
    workingDir = coreDir
    commandLine(cargo, "build", "--release", "--lib", "--target", "aarch64-linux-android")
    doFirst { environment("CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", ndkDir.get().file(linkerPath).asFile.absolutePath) }
    doLast {
        copy {
            from(coreDir.resolve("target/aarch64-linux-android/release/libromcloud_emu.so"))
            into(coreLibs.get().dir("arm64-v8a"))
        }
    }
}
android.sourceSets.getByName("main").jniLibs.directories.add(coreLibs.get().asFile.path)
tasks.named("preBuild") { dependsOn(buildCore) }

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.material3)
    implementation(libs.compose.material.icons.extended)
    testImplementation(libs.junit)
}
