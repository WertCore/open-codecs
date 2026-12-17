// Root build script: plugin versions only.
// AGP 8.7.3 pairs with Gradle 8.9+ and JDK 17; Kotlin 2.0.21 pairs with
// AGP 8.7.x.  The app module applies both with `apply false` here so
// versions are declared once.
plugins {
    id("com.android.application") version "8.7.3" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
}
