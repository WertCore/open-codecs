plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.opencodecs.ocphotos"
    // Android 8.0 (API 26): adaptive launcher icons, modern SAF, and
    // the scoped-storage-friendly intent flows this viewer relies on,
    // while covering essentially every device in use.  See README.
    compileSdk = 35

    defaultConfig {
        applicationId = "org.opencodecs.ocphotos"
        minSdk = 26
        targetSdk = 35
        versionCode = 2
        versionName = "1.0.0"

        // The native library arrives prebuilt in jniLibs (built from
        // android/oc-heic-jni with cargo-ndk; see android/README.md).
        ndk {
            // arm64 phones are the target; x86_64 is for the emulator.
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {
        release {
            // The viewer is small and dependency-free; shrinking is
            // left off until a release build exists to measure.
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

// Deliberately nothing at run time: the activities are framework
// android.app.Activity and sharing uses a framework ContentProvider, so
// the app builds with only the Android SDK platform.  JUnit is for the
// tests of src/test, which need no device: ./gradlew test
dependencies {
    testImplementation("junit:junit:4.13.2")
}
