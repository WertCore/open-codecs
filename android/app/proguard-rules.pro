# The JNI entry points are looked up by symbol name
# (Java_org_opencodecs_ocphotos_HeicNative_decode / _decodeSized /
# _version), and HeicNative is instantiated from Kotlin, so nothing
# here is obfuscated away even if minification is enabled later.
-keep class org.opencodecs.ocphotos.HeicNative { *; }
-keep class org.opencodecs.ocphotos.GalleryActivity { *; }
-keep class org.opencodecs.ocphotos.ViewerActivity { *; }
