# The JNI entry points are looked up by symbol name
# (Java_org_opencodecs_heicviewer_HeicNative_decode / _version), and
# HeicNative is instantiated from Kotlin, so nothing here is obfuscated
# away even if minification is enabled later.
-keep class org.opencodecs.heicviewer.HeicNative { *; }
-keep class org.opencodecs.heicviewer.MainActivity { *; }
