// Gradle settings for the OC HEIC Viewer app.
// The Rust JNI crate (oc-heic-jni) is NOT a Gradle subproject: it is
// built with cargo-ndk / rustup and its .so staged into
// app/src/main/jniLibs/<abi>/.  See android/README.md.

pluginManagement {
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "oc-heic-viewer"
include(":app")
