//! A minimal memory allocator and media sample, used when the renderer does not
//! supply its own (the EVR and VMR do; a null renderer may not).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use windows::core::{implement, Result};
use windows::Win32::Foundation::{BOOL, E_NOTIMPL, E_POINTER, S_FALSE, S_OK};
use windows::Win32::Media::DirectShow::{
    ALLOCATOR_PROPERTIES, IMediaSample, IMediaSample_Impl, IMemAllocator, IMemAllocator_Impl,
    VFW_E_NOT_COMMITTED,
};

struct AllocState {
    props: ALLOCATOR_PROPERTIES,
    committed: bool,
}

#[implement(IMemAllocator)]
pub struct MemAllocator {
    state: Mutex<AllocState>,
}

impl MemAllocator {
    pub fn new() -> IMemAllocator {
        MemAllocator {
            state: Mutex::new(AllocState {
                props: ALLOCATOR_PROPERTIES {
                    cBuffers: 4,
                    cbBuffer: 1,
                    cbAlign: 1,
                    cbPrefix: 0,
                },
                committed: false,
            }),
        }
        .into()
    }
}

impl IMemAllocator_Impl for MemAllocator_Impl {
    fn SetProperties(&self, prequest: *const ALLOCATOR_PROPERTIES) -> Result<ALLOCATOR_PROPERTIES> {
        if prequest.is_null() {
            return Err(E_POINTER.into());
        }
        let request = unsafe { *prequest };
        let mut state = self.this.state.lock().unwrap();
        state.props = ALLOCATOR_PROPERTIES {
            cBuffers: request.cBuffers.max(1),
            cbBuffer: request.cbBuffer.max(1),
            cbAlign: request.cbAlign.max(1),
            cbPrefix: request.cbPrefix.max(0),
        };
        Ok(state.props)
    }

    fn GetProperties(&self) -> Result<ALLOCATOR_PROPERTIES> {
        Ok(self.this.state.lock().unwrap().props)
    }

    fn Commit(&self) -> Result<()> {
        self.this.state.lock().unwrap().committed = true;
        Ok(())
    }

    fn Decommit(&self) -> Result<()> {
        self.this.state.lock().unwrap().committed = false;
        Ok(())
    }

    fn GetBuffer(
        &self,
        ppbuffer: *mut Option<IMediaSample>,
        _pstarttime: *const i64,
        _pendtime: *const i64,
        _dwflags: u32,
    ) -> Result<()> {
        if ppbuffer.is_null() {
            return Err(E_POINTER.into());
        }
        let size = {
            let state = self.this.state.lock().unwrap();
            if !state.committed {
                return Err(VFW_E_NOT_COMMITTED.into());
            }
            state.props.cbBuffer.max(1) as usize
        };
        let sample: IMediaSample = MemSample::new(size).into();
        unsafe { *ppbuffer = Some(sample) };
        Ok(())
    }

    fn ReleaseBuffer(&self, _pbuffer: Option<&IMediaSample>) -> Result<()> {
        Ok(())
    }
}

#[implement(IMediaSample)]
pub struct MemSample {
    data: Mutex<Vec<u8>>,
    time: Mutex<Option<(i64, i64)>>,
    length: AtomicUsize,
    sync: AtomicBool,
    preroll: AtomicBool,
    discontinuity: AtomicBool,
}

impl MemSample {
    fn new(size: usize) -> MemSample {
        MemSample {
            data: Mutex::new(vec![0u8; size]),
            time: Mutex::new(None),
            length: AtomicUsize::new(0),
            sync: AtomicBool::new(true),
            preroll: AtomicBool::new(false),
            discontinuity: AtomicBool::new(false),
        }
    }
}

impl IMediaSample_Impl for MemSample_Impl {
    fn GetPointer(&self) -> Result<*mut u8> {
        let mut data = self.this.data.lock().unwrap();
        Ok(data.as_mut_ptr())
    }

    fn GetSize(&self) -> i32 {
        self.this.data.lock().unwrap().len() as i32
    }

    fn GetTime(&self, ptimestart: *mut i64, ptimeend: *mut i64) -> Result<()> {
        if ptimestart.is_null() || ptimeend.is_null() {
            return Err(E_POINTER.into());
        }
        let time = *self.this.time.lock().unwrap();
        let (start, end) = time.unwrap_or((0, 0));
        unsafe {
            *ptimestart = start;
            *ptimeend = end;
        }
        Ok(())
    }

    fn SetTime(&self, ptimestart: *const i64, ptimeend: *const i64) -> Result<()> {
        let mut time = self.this.time.lock().unwrap();
        if ptimestart.is_null() || ptimeend.is_null() {
            *time = None;
        } else {
            *time = Some((unsafe { *ptimestart }, unsafe { *ptimeend }));
        }
        Ok(())
    }

    fn IsSyncPoint(&self) -> windows::core::HRESULT {
        if self.this.sync.load(Ordering::Relaxed) {
            S_OK
        } else {
            S_FALSE
        }
    }

    fn SetSyncPoint(&self, bissyncpoint: BOOL) -> Result<()> {
        self.this.sync.store(bissyncpoint.as_bool(), Ordering::Relaxed);
        Ok(())
    }

    fn IsPreroll(&self) -> windows::core::HRESULT {
        if self.this.preroll.load(Ordering::Relaxed) {
            S_OK
        } else {
            S_FALSE
        }
    }

    fn SetPreroll(&self, bispreroll: BOOL) -> Result<()> {
        self.this.preroll.store(bispreroll.as_bool(), Ordering::Relaxed);
        Ok(())
    }

    fn GetActualDataLength(&self) -> i32 {
        self.this.length.load(Ordering::Relaxed) as i32
    }

    fn SetActualDataLength(&self, length: i32) -> Result<()> {
        let wanted = length.max(0) as usize;
        let mut data = self.this.data.lock().unwrap();
        // Some upstreams ignore the allocator's buffer size; grow instead of
        // silently truncating so the whole frame still reaches the decoder.
        if wanted > data.len() {
            data.resize(wanted, 0);
        }
        self.this.length.store(wanted, Ordering::Relaxed);
        Ok(())
    }

    fn GetMediaType(&self) -> Result<*mut windows::Win32::Media::MediaFoundation::AM_MEDIA_TYPE> {
        Err(E_NOTIMPL.into())
    }

    fn SetMediaType(
        &self,
        _pmediatype: *const windows::Win32::Media::MediaFoundation::AM_MEDIA_TYPE,
    ) -> Result<()> {
        Ok(())
    }

    fn IsDiscontinuity(&self) -> windows::core::HRESULT {
        if self.this.discontinuity.load(Ordering::Relaxed) {
            S_OK
        } else {
            S_FALSE
        }
    }

    fn SetDiscontinuity(&self, bdiscontinuity: BOOL) -> Result<()> {
        self.this.discontinuity.store(bdiscontinuity.as_bool(), Ordering::Relaxed);
        Ok(())
    }

    fn GetMediaTime(&self, _ptimestart: *mut i64, _ptimeend: *mut i64) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn SetMediaTime(&self, _ptimestart: *const i64, _ptimeend: *const i64) -> Result<()> {
        Ok(())
    }
}