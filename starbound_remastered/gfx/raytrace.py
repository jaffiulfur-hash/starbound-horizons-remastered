"""Hardware ray tracing: sun shadows and reflections between ships, stations and rocks.

OpenGL can't use a graphics card's ray-tracing cores, so this small Vulkan part does (NVIDIA RTX, and any other
card with ``VK_KHR_ray_query``). The rest of the game stays in OpenGL:

* the renderer hands over what it is about to draw (:class:`Instance`: a mesh, its matrix, its light);
* a compute shader (``assets/shaders/trace.comp``) finds what each pixel sees, whether the sun reaches it, and
  what it mirrors, and writes two images of the 3D view's size;
* those images live in memory both APIs share (``VK_KHR_external_memory``, ``GL_EXT_memory_object``), and the
  mesh and rock shaders read them (``shaders.RAY_TRACED``).

Where that sharing is missing or fails its test (:meth:`RayTracer._try_sharing`), or OpenGL runs on another GPU, the
images are copied through main memory instead: some milliseconds more a frame, but it works with any driver.

Nothing goes from OpenGL to Vulkan but numbers, so Vulkan never waits for OpenGL. Vulkan writes the images in
turn (``RING``), so a frame OpenGL is still drawing keeps its own (a fence makes sure). Shadows and reflections use fixed ray
directions: there is no noise, and so no denoiser.

:func:`create` returns ``None``, with the reason in :data:`unavailable`, wherever any of it is missing. The ``vulkan``
package is optional too. A failure while running switches ray tracing off and the game carries on.
"""

from __future__ import annotations

import ctypes
import logging
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from starbound_remastered.gfx import gltex

log = logging.getLogger(__name__)

SHADER = Path(__file__).resolve().parent.parent / "assets" / "shaders" / "trace.comp.spv"
RING = 3  # image pairs written in turn
UNITS = (36, 37)  # texture units of the light and reflection images
MAX_INSTANCES = 4096
INSTANCE_BYTES = 80  # trace.comp's Instance
TIMEOUT_NS = 20_000_000_000  # generous: software Vulkan compiles its shaders on first use
# Core since Vulkan 1.2, but missing from the bindings: buffer usage and memory flag "shader device address".
BUFFER_ADDRESS, MEMORY_ADDRESS = 0x20000, 0x2
WINDOWS = sys.platform == "win32"

unavailable = ""  # why the last create() failed, for the settings screen

GL_TEXTURE_2D = 0x0DE1
GL_RGBA16F = 0x881A
GL_NEAREST = 0x2600
GL_CLAMP_TO_EDGE = 0x812F
GL_DEVICE_UUID_EXT = 0x9597
GL_NUM_DEVICE_UUIDS_EXT = 0x9596
GL_DEDICATED_MEMORY_OBJECT_EXT = 0x9581
GL_HANDLE_TYPE_OPAQUE_FD_EXT = 0x9586
GL_HANDLE_TYPE_OPAQUE_WIN32_EXT = 0x9587
GL_LAYOUT_GENERAL_EXT = 0x958D

_uint, _int, _u64, _ptr = ctypes.c_uint, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p
_uints = ctypes.POINTER(_uint)
GL_RGBA, GL_FLOAT, GL_HALF_FLOAT = 0x1908, 0x1406, 0x140B
GL_PIXEL_PACK_BUFFER = 0x88EB
TEST_COLOUR = (0.25, 0.5, 0.75, 1.0)
_GL = {
    "glGetUnsignedBytei_vEXT": (_uint, _uint, _ptr),
    "glCreateMemoryObjectsEXT": (_int, _uints),
    "glDeleteMemoryObjectsEXT": (_int, _uints),
    "glMemoryObjectParameterivEXT": (_uint, _uint, ctypes.POINTER(_int)),
    "glTexStorageMem2DEXT": (_uint, _int, _uint, _int, _int, _uint, _u64),
}
_GL_SYNC = {  # name: (result, arguments)
    "glFenceSync": (_ptr, (_uint, _uint)),
    "glClientWaitSync": (_uint, (_ptr, _uint, _u64)),
    "glDeleteSync": (None, (_ptr,)),
}
GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117
GL_SYNC_FLUSH_COMMANDS_BIT = 1
_GL_IMPORT = ("glImportMemoryWin32HandleEXT", (_uint, _u64, _uint, _ptr)) if WINDOWS else \
    ("glImportMemoryFdEXT", (_uint, _u64, _uint, _int))
_GL_SEMAPHORE = {
    "glGenSemaphoresEXT": (_int, _uints),
    "glDeleteSemaphoresEXT": (_int, _uints),
    "glWaitSemaphoreEXT": (_uint, _uint, _uints, _uint, _uints, _uints),
    ("glImportSemaphoreWin32HandleEXT" if WINDOWS else "glImportSemaphoreFdEXT"):
        (_uint, _uint, _ptr if WINDOWS else _int),
}


class Unavailable(RuntimeError):
    """This computer can't do it (the message says why)."""


@dataclass
class Instance:
    """Something to trace this frame."""

    mesh: Any  # hashable; the key its geometry is kept under
    buffers: Any  # () -> (vertex bytes, index bytes): called once per mesh
    matrix: tuple  # column-major 4x4, rotation and uniform scale
    tint: tuple = (1.0, 1.0, 1.0)
    vertex_color: bool = True
    emissive: tuple = (0.0, 0.0, 0.0)
    light_dir: tuple = (0.0, 1.0, 0.0)
    light_color: tuple = (1.0, 1.0, 1.0)


@dataclass
class _Buffer:
    handle: Any
    memory: Any
    size: int
    address: int
    mapped: Any = None


@dataclass
class _Geometry:
    vertices: _Buffer
    indices: _Buffer
    storage: _Buffer
    accel: Any
    address: int


@dataclass
class _Image:
    image: Any
    memory: Any
    view: Any
    texture: int
    memory_object: int  # 0: not shared
    copy: Any = None  # not shared: the buffer it is copied through


class _Vulkan:
    """The ``vulkan`` package, keeping every structure made until :meth:`forget`: a structure copied into a list
    leaves what it points to behind, and Python would free that before Vulkan reads it."""

    def __init__(self, module: Any) -> None:
        self._module = module
        self._kept: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._module, name)
        if name.startswith("Vk") and not isinstance(value, type):
            make = value

            def value(*args: Any, **kwargs: Any) -> Any:
                made = make(*args, **kwargs)
                self._kept.append(made)
                return made
        setattr(self, name, value)
        return value

    def forget(self) -> None:
        self._kept.clear()


def _gl_functions(names: dict) -> dict[str, Any]:
    find = gltex._proc_address()
    out = {}
    for name, args in names.items():
        result, args = args if args and isinstance(args[-1], tuple) else (None, args)
        address = find(name.encode())
        if not address:
            raise Unavailable(f"OpenGL function {name} is missing")
        out[name] = ctypes.CFUNCTYPE(result, *args)(address)
    return out


class RayTracer:
    def __init__(self, extensions: set[str], share: bool = True) -> None:
        """For the current OpenGL context. ``share``: on its GPU, in shared memory; else any GPU that can, copying."""
        try:
            import vulkan as vk
        except (ImportError, OSError) as error:  # OSError: no Vulkan driver installed
            raise Unavailable(f"Vulkan is not installed ({error})") from error
        self.vk = vk = _Vulkan(vk)
        suffix = "win32" if WINDOWS else "fd"
        self.share = share
        if share and not {"GL_EXT_memory_object", f"GL_EXT_memory_object_{suffix}"} <= extensions:
            raise Unavailable("this OpenGL driver can't share images with Vulkan")
        self.gl = _gl_functions({**_GL, **_GL_SYNC, _GL_IMPORT[0]: _GL_IMPORT[1]} if share else _GL_SYNC)
        self.semaphores_shared = share and {"GL_EXT_semaphore", f"GL_EXT_semaphore_{suffix}"} <= extensions
        if self.semaphores_shared:
            self.gl.update(_gl_functions(_GL_SEMAPHORE))
        self.step = "starting"  # what it was doing, for the log when that fails
        self.instance = self.device = None
        self.geometry: dict[Any, _Geometry] = {}
        self.images: list[tuple[_Image, _Image]] = []
        self.semaphores: list[tuple[Any, int]] = []
        self.size = (0, 0)
        self.traced = False  # the current turn's images are in use
        self.turn = 0
        self.fences: dict[int, Any] = {}  # turn: when OpenGL is done with its images
        self._buffers: list[_Buffer] = []
        self._tlas: tuple[Any, _Buffer, _Buffer, int] | None = None
        try:
            self._open(suffix)
            if share:
                self.step = "sharing memory with OpenGL"
                self._try_sharing()
        except vk.VkError as error:
            self.release()
            raise Unavailable(f"Vulkan failed while {self.step} ({type(error).__name__})") from error
        except Exception:
            self.release()
            raise

    # Setting up ----------------------------------------------------------------------------------------------
    def _open(self, suffix: str) -> None:
        vk = self.vk
        self.step = "starting its driver"
        app = vk.VkApplicationInfo(pApplicationName="Starbound Horizons Remastered", apiVersion=vk.VK_MAKE_VERSION(1, 2, 0))
        self.instance = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app), None)
        needed = ["VK_KHR_acceleration_structure", "VK_KHR_ray_query", "VK_KHR_deferred_host_operations"]
        if self.share:
            needed.append(f"VK_KHR_external_memory_{suffix}")
        if self.semaphores_shared:
            needed.append(f"VK_KHR_external_semaphore_{suffix}")
        self.step = "looking for the graphics card"
        self.physical = self._same_gpu(needed) if self.share else self._any_gpu(needed)
        self.name = vk.vkGetPhysicalDeviceProperties(self.physical).deviceName
        families = vk.vkGetPhysicalDeviceQueueFamilyProperties(self.physical)
        family = next(i for i, f in enumerate(families) if f.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)
        self.step = "opening the graphics card"
        query = vk.VkPhysicalDeviceRayQueryFeaturesKHR(rayQuery=1)
        accel = vk.VkPhysicalDeviceAccelerationStructureFeaturesKHR(accelerationStructure=1, pNext=query)
        address = vk.VkPhysicalDeviceVulkan12Features(bufferDeviceAddress=1, pNext=accel)
        self.device = vk.vkCreateDevice(self.physical, vk.VkDeviceCreateInfo(
            pNext=address, pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(queueFamilyIndex=family, pQueuePriorities=[1.0])],
            ppEnabledExtensionNames=needed), None)
        self.queue = vk.vkGetDeviceQueue(self.device, family, 0)
        names = ["vkCreateAccelerationStructureKHR", "vkDestroyAccelerationStructureKHR",
                 "vkGetAccelerationStructureBuildSizesKHR", "vkCmdBuildAccelerationStructuresKHR"]
        if self.share:
            names.append("vkGetMemoryWin32HandleKHR" if WINDOWS else "vkGetMemoryFdKHR")
        if self.semaphores_shared:
            names.append("vkGetSemaphoreWin32HandleKHR" if WINDOWS else "vkGetSemaphoreFdKHR")
        self.ext = {n: vk.vkGetDeviceProcAddr(self.device, n) for n in names}
        self.memory_types = vk.vkGetPhysicalDeviceMemoryProperties(self.physical)
        limits = vk.VkPhysicalDeviceAccelerationStructurePropertiesKHR()
        vk.vkGetPhysicalDeviceProperties2(self.physical, vk.VkPhysicalDeviceProperties2(pNext=limits))
        self.scratch_align = max(1, limits.minAccelerationStructureScratchOffsetAlignment)
        self.pool = vk.vkCreateCommandPool(self.device, vk.VkCommandPoolCreateInfo(
            queueFamilyIndex=family, flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT), None)
        self.commands = vk.vkAllocateCommandBuffers(self.device, vk.VkCommandBufferAllocateInfo(
            commandPool=self.pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
        self.fence = vk.vkCreateFence(self.device, vk.VkFenceCreateInfo(), None)
        self.step = "compiling the shader"
        self._pipeline()
        self.step = "making buffers"
        storage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        build = vk.VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
        self.records = self._buffer(MAX_INSTANCES * INSTANCE_BYTES, storage)
        self.tlas_input = self._buffer(MAX_INSTANCES * 64, build)

    def _same_gpu(self, needed: list[str]) -> Any:
        """The Vulkan device that is the OpenGL context's GPU, if it can trace rays."""
        vk = self.vk
        uuid = (ctypes.c_ubyte * 16)()
        self.gl["glGetUnsignedBytei_vEXT"](GL_DEVICE_UUID_EXT, 0, uuid)
        seen = []
        for device in vk.vkEnumeratePhysicalDevices(self.instance):
            ids = vk.VkPhysicalDeviceIDProperties()
            vk.vkGetPhysicalDeviceProperties2(device, vk.VkPhysicalDeviceProperties2(pNext=ids))
            seen.append(vk.vkGetPhysicalDeviceProperties(device).deviceName)
            if bytes(ids.deviceUUID) != bytes(uuid):
                continue
            have = {e.extensionName for e in vk.vkEnumerateDeviceExtensionProperties(device, None)}
            missing = sorted(set(needed) - have)
            if missing:
                log.info("%s lacks %s", seen[-1], ", ".join(missing))
                raise Unavailable(f"{seen[-1]} or its driver has no ray tracing")
            return device
        log.info("Vulkan devices: %s; OpenGL's id: %s", seen, bytes(uuid).hex())
        raise Unavailable(f"Vulkan sees {', '.join(seen) or 'no card'}, but not the card the game runs on")

    def _any_gpu(self, needed: list[str]) -> Any:
        """The best Vulkan device that can trace rays: a discrete one if there is one."""
        vk = self.vk
        seen, able = [], []
        for device in vk.vkEnumeratePhysicalDevices(self.instance):
            props = vk.vkGetPhysicalDeviceProperties(device)
            have = {e.extensionName for e in vk.vkEnumerateDeviceExtensionProperties(device, None)}
            missing = sorted(set(needed) - have)
            seen.append(f"{props.deviceName} (lacks {', '.join(missing)})" if missing else props.deviceName)
            if not missing:
                able.append((props.deviceType != vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, len(able), device))
        log.info("Vulkan devices: %s", "; ".join(seen) or "none")
        if not able:
            raise Unavailable("no graphics card here has ray tracing, or its driver is too old")
        return min(able, key=lambda a: a[:2])[2]

    def _try_sharing(self) -> None:
        """Fill a small image in Vulkan and read it back in OpenGL."""
        vk, g = self.vk, gltex.gl()
        size = (16, 16)
        image = self._image(size)
        try:
            if self.semaphores_shared:
                self.semaphores.append(self._semaphore())
            cmd = self._begin()
            self._to_general(cmd, [image], vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            vk.vkCmdClearColorImage(cmd, image.image, vk.VK_IMAGE_LAYOUT_GENERAL, vk.VkClearColorValue(float32=TEST_COLOUR), 1,
                                    [self._range()])
            self._barrier(cmd, (vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_ACCESS_TRANSFER_WRITE_BIT),
                          (vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, vk.VK_ACCESS_MEMORY_READ_BIT))
            self._submit(self.semaphores[0][0] if self.semaphores else None)
            if self.semaphores:
                self._gl_wait(self.semaphores[0][1], [image])
            pixels = np.zeros((*size, 4), "f4")
            g.glActiveTexture(gltex.GL_TEXTURE0 + gltex.UPLOAD_UNIT)
            g.glBindTexture(GL_TEXTURE_2D, image.texture)
            g.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
            g.glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, pixels.ctypes.data)
            error = g.glGetError()
            if error or not np.allclose(pixels, TEST_COLOUR, atol=0.01):
                raise Unavailable(f"the shared image didn't arrive (error 0x{error:x}, {pixels[0, 0].tolist()})")
        finally:
            self._free_image(image)
            self._free_images()

    def _pipeline(self) -> None:
        vk, stage = self.vk, self.vk.VK_SHADER_STAGE_COMPUTE_BIT
        kinds = (vk.VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 vk.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, vk.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
        self.set_layout = vk.vkCreateDescriptorSetLayout(self.device, vk.VkDescriptorSetLayoutCreateInfo(pBindings=[
            vk.VkDescriptorSetLayoutBinding(binding=i, descriptorType=k, descriptorCount=1, stageFlags=stage)
            for i, k in enumerate(kinds)]), None)
        self.layout = vk.vkCreatePipelineLayout(self.device, vk.VkPipelineLayoutCreateInfo(
            pSetLayouts=[self.set_layout],
            pPushConstantRanges=[vk.VkPushConstantRange(stageFlags=stage, offset=0, size=96)]), None)
        code = SHADER.read_bytes()
        module = vk.vkCreateShaderModule(self.device, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
        self.pipeline = vk.vkCreateComputePipelines(self.device, None, 1, [vk.VkComputePipelineCreateInfo(
            stage=vk.VkPipelineShaderStageCreateInfo(stage=stage, module=module, pName="main"), layout=self.layout)],
            None)[0]
        vk.vkDestroyShaderModule(self.device, module, None)
        self.descriptor_pool = vk.vkCreateDescriptorPool(self.device, vk.VkDescriptorPoolCreateInfo(
            maxSets=RING, pPoolSizes=[vk.VkDescriptorPoolSize(type=k, descriptorCount=RING * 2) for k in set(kinds)]), None)
        self.sets = vk.vkAllocateDescriptorSets(self.device, vk.VkDescriptorSetAllocateInfo(
            descriptorPool=self.descriptor_pool, pSetLayouts=[self.set_layout] * RING))

    # Memory --------------------------------------------------------------------------------------------------
    def _memory_type(self, bits: int, *wanted: int) -> int:
        """The first memory type with one of the ``wanted`` property sets, best first."""
        for flags in wanted:
            for i in range(self.memory_types.memoryTypeCount):
                if bits & (1 << i) and self.memory_types.memoryTypes[i].propertyFlags & flags == flags:
                    return i
        raise Unavailable("no suitable Vulkan memory")

    def _buffer(self, size: int, usage: int, data: bytes | None = None, host: bool = True,
                read_back: bool = False) -> _Buffer:
        vk = self.vk
        size = max(size, 16)
        handle = vk.vkCreateBuffer(self.device, vk.VkBufferCreateInfo(
            size=size, usage=usage | BUFFER_ADDRESS,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        need = vk.vkGetBufferMemoryRequirements(self.device, handle)
        local = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        visible = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        kind = self._memory_type(need.memoryTypeBits, *((local | visible, visible) if host else (local,)))
        if read_back:  # cached memory: reading the other kind is very slow
            kind = self._memory_type(need.memoryTypeBits, visible | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, visible)
        flags = vk.VkMemoryAllocateFlagsInfo(flags=MEMORY_ADDRESS)
        memory = vk.vkAllocateMemory(self.device, vk.VkMemoryAllocateInfo(
            pNext=flags, allocationSize=need.size, memoryTypeIndex=kind), None)
        vk.vkBindBufferMemory(self.device, handle, memory, 0)
        address = self._address("vkGetBufferDeviceAddress", vk.VkBufferDeviceAddressInfo(buffer=handle))
        mapped = vk.vkMapMemory(self.device, memory, 0, size, 0) if host else None
        if data:
            mapped[:len(data)] = data
        out = _Buffer(handle, memory, size, address, mapped)
        self._buffers.append(out)
        return out

    def _address(self, function: str, info: Any) -> int:
        """A device address (the bindings return the wrong thing for these functions, so they are called directly)."""
        vk = self.vk
        fn = vk.ffi.cast(f"PFN_{function}", vk.lib.vkGetDeviceProcAddr(self.device, function.encode()))
        return int(fn(self.device, vk.ffi.addressof(info)))

    def _free(self, buffer: _Buffer) -> None:
        self._buffers.remove(buffer)
        self.vk.vkDestroyBuffer(self.device, buffer.handle, None)
        self.vk.vkFreeMemory(self.device, buffer.memory, None)

    def _image(self, size: tuple[int, int]) -> _Image:
        """An RGBA16F image Vulkan writes and OpenGL samples, in the same memory if they share."""
        vk, g, gl = self.vk, gltex.gl(), self.gl
        if not self.share:
            return self._copied_image(size)
        kind = vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT if WINDOWS else \
            vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
        image = vk.vkCreateImage(self.device, vk.VkImageCreateInfo(
            pNext=vk.VkExternalMemoryImageCreateInfo(handleTypes=kind), imageType=vk.VK_IMAGE_TYPE_2D,
            format=vk.VK_FORMAT_R16G16B16A16_SFLOAT, extent=vk.VkExtent3D(size[0], size[1], 1), mipLevels=1,
            arrayLayers=1, samples=vk.VK_SAMPLE_COUNT_1_BIT, tiling=vk.VK_IMAGE_TILING_OPTIMAL,
            usage=vk.VK_IMAGE_USAGE_STORAGE_BIT | vk.VK_IMAGE_USAGE_SAMPLED_BIT | vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE, initialLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED), None)
        need = vk.vkGetImageMemoryRequirements(self.device, image)
        dedicated = vk.VkMemoryDedicatedAllocateInfo(image=image)
        memory = vk.vkAllocateMemory(self.device, vk.VkMemoryAllocateInfo(
            pNext=vk.VkExportMemoryAllocateInfo(handleTypes=kind, pNext=dedicated), allocationSize=need.size,
            memoryTypeIndex=self._memory_type(need.memoryTypeBits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)), None)
        vk.vkBindImageMemory(self.device, image, memory, 0)
        view = vk.vkCreateImageView(self.device, vk.VkImageViewCreateInfo(
            image=image, viewType=vk.VK_IMAGE_VIEW_TYPE_2D, format=vk.VK_FORMAT_R16G16B16A16_SFLOAT,
            subresourceRange=self._range()), None)
        mem, tex, one = _uint(0), _uint(0), _int(1)
        gltex.CompressedArray._drain()
        gl["glCreateMemoryObjectsEXT"](1, ctypes.byref(mem))
        gl["glMemoryObjectParameterivEXT"](mem, GL_DEDICATED_MEMORY_OBJECT_EXT, ctypes.byref(one))
        if WINDOWS:
            handle = self._handle(self.ext["vkGetMemoryWin32HandleKHR"](self.device, vk.VkMemoryGetWin32HandleInfoKHR(
                memory=memory, handleType=kind)))
            gl[_GL_IMPORT[0]](mem, need.size, GL_HANDLE_TYPE_OPAQUE_WIN32_EXT, handle)
            ctypes.windll.kernel32.CloseHandle(_ptr(handle))  # OpenGL keeps its own
        else:
            fd = self.ext["vkGetMemoryFdKHR"](self.device, vk.VkMemoryGetFdInfoKHR(memory=memory, handleType=kind))
            gl[_GL_IMPORT[0]](mem, need.size, GL_HANDLE_TYPE_OPAQUE_FD_EXT, fd)  # OpenGL closes it
        g.glGenTextures(1, ctypes.byref(tex))
        g.glActiveTexture(gltex.GL_TEXTURE0 + gltex.UPLOAD_UNIT)
        g.glBindTexture(GL_TEXTURE_2D, tex)
        gl["glTexStorageMem2DEXT"](GL_TEXTURE_2D, 1, GL_RGBA16F, size[0], size[1], mem, 0)
        for name, value in ((gltex.GL_TEXTURE_MIN_FILTER, GL_NEAREST), (gltex.GL_TEXTURE_MAG_FILTER, GL_NEAREST),
                            (gltex.GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (gltex.GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)):
            g.glTexParameteri(GL_TEXTURE_2D, name, value)
        error = g.glGetError()
        out = _Image(image, memory, view, tex.value, mem.value)
        if error:
            self._free_image(out)
            raise Unavailable(f"OpenGL refused the shared image (error 0x{error:x})")
        return out

    def _copied_image(self, size: tuple[int, int]) -> _Image:
        vk, g = self.vk, gltex.gl()
        image = vk.vkCreateImage(self.device, vk.VkImageCreateInfo(
            imageType=vk.VK_IMAGE_TYPE_2D, format=vk.VK_FORMAT_R16G16B16A16_SFLOAT,
            extent=vk.VkExtent3D(size[0], size[1], 1), mipLevels=1, arrayLayers=1, samples=vk.VK_SAMPLE_COUNT_1_BIT,
            tiling=vk.VK_IMAGE_TILING_OPTIMAL, usage=vk.VK_IMAGE_USAGE_STORAGE_BIT | vk.VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE, initialLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED), None)
        need = vk.vkGetImageMemoryRequirements(self.device, image)
        memory = vk.vkAllocateMemory(self.device, vk.VkMemoryAllocateInfo(
            allocationSize=need.size,
            memoryTypeIndex=self._memory_type(need.memoryTypeBits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)), None)
        vk.vkBindImageMemory(self.device, image, memory, 0)
        view = vk.vkCreateImageView(self.device, vk.VkImageViewCreateInfo(
            image=image, viewType=vk.VK_IMAGE_VIEW_TYPE_2D, format=vk.VK_FORMAT_R16G16B16A16_SFLOAT,
            subresourceRange=self._range()), None)
        tex = _uint(0)
        g.glGenTextures(1, ctypes.byref(tex))
        g.glActiveTexture(gltex.GL_TEXTURE0 + gltex.UPLOAD_UNIT)
        g.glBindTexture(GL_TEXTURE_2D, tex)
        g.glBindBuffer(gltex.GL_PIXEL_UNPACK_BUFFER, 0)
        g.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, size[0], size[1], 0, GL_RGBA, GL_HALF_FLOAT, None)
        for name, value in ((gltex.GL_TEXTURE_MIN_FILTER, GL_NEAREST), (gltex.GL_TEXTURE_MAG_FILTER, GL_NEAREST),
                            (gltex.GL_TEXTURE_MAX_LEVEL, 0)):
            g.glTexParameteri(GL_TEXTURE_2D, name, value)
        return _Image(image, memory, view, tex.value, 0, self._buffer(
            size[0] * size[1] * 8, vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT, read_back=True))

    def _upload(self, image: _Image) -> None:
        """The traced picture, copied to main memory by the GPU, into OpenGL's texture."""
        g, ffi = gltex.gl(), self.vk.ffi
        g.glActiveTexture(gltex.GL_TEXTURE0 + gltex.UPLOAD_UNIT)
        g.glBindTexture(GL_TEXTURE_2D, image.texture)
        g.glBindBuffer(gltex.GL_PIXEL_UNPACK_BUFFER, 0)
        g.glPixelStorei(gltex.GL_UNPACK_ALIGNMENT, 4)
        g.glPixelStorei(gltex.GL_UNPACK_ROW_LENGTH, 0)
        g.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, *self.size, GL_RGBA, GL_HALF_FLOAT,
                          int(ffi.cast("uintptr_t", ffi.from_buffer(image.copy.mapped))))

    def _handle(self, value: Any) -> int:
        """A Windows HANDLE from the bindings, as a number."""
        return value if isinstance(value, int) else int(self.vk.ffi.cast("uintptr_t", value))

    def _free_image(self, image: _Image) -> None:
        gltex.gl().glDeleteTextures(1, ctypes.byref(_uint(image.texture)))
        if image.memory_object:
            self.gl["glDeleteMemoryObjectsEXT"](1, ctypes.byref(_uint(image.memory_object)))
        if image.copy is not None:
            self._free(image.copy)
        self.vk.vkDestroyImageView(self.device, image.view, None)
        self.vk.vkDestroyImage(self.device, image.image, None)
        self.vk.vkFreeMemory(self.device, image.memory, None)

    def _semaphore(self) -> tuple[Any, int]:
        """A semaphore Vulkan signals and OpenGL waits for: OpenGL then sees the new image contents."""
        vk, gl = self.vk, self.gl
        kind = vk.VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT if WINDOWS else \
            vk.VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
        semaphore = vk.vkCreateSemaphore(self.device, vk.VkSemaphoreCreateInfo(
            pNext=vk.VkExportSemaphoreCreateInfo(handleTypes=kind)), None)
        name = _uint(0)
        gl["glGenSemaphoresEXT"](1, ctypes.byref(name))
        if WINDOWS:
            handle = self._handle(self.ext["vkGetSemaphoreWin32HandleKHR"](
                self.device, vk.VkSemaphoreGetWin32HandleInfoKHR(semaphore=semaphore, handleType=kind)))
            gl["glImportSemaphoreWin32HandleEXT"](name, GL_HANDLE_TYPE_OPAQUE_WIN32_EXT, handle)
            ctypes.windll.kernel32.CloseHandle(_ptr(handle))
        else:
            fd = self.ext["vkGetSemaphoreFdKHR"](self.device, vk.VkSemaphoreGetFdInfoKHR(semaphore=semaphore, handleType=kind))
            gl["glImportSemaphoreFdEXT"](name, GL_HANDLE_TYPE_OPAQUE_FD_EXT, fd)
        return semaphore, name.value

    def _range(self) -> Any:
        return self.vk.VkImageSubresourceRange(self.vk.VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1)

    # Commands ------------------------------------------------------------------------------------------------
    def _begin(self) -> Any:
        vk = self.vk
        vk.vkResetCommandBuffer(self.commands, 0)
        vk.vkBeginCommandBuffer(self.commands, vk.VkCommandBufferBeginInfo(
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        return self.commands

    def _submit(self, signal: Any = None) -> None:
        """Run the commands and wait for them (they are short; Vulkan never waits for OpenGL)."""
        vk = self.vk
        vk.vkEndCommandBuffer(self.commands)
        info = vk.VkSubmitInfo(pCommandBuffers=[self.commands], pSignalSemaphores=[signal] if signal else [])
        vk.vkResetFences(self.device, 1, [self.fence])
        vk.vkQueueSubmit(self.queue, 1, [info], self.fence)
        vk.vkWaitForFences(self.device, 1, [self.fence], True, TIMEOUT_NS)

    def _barrier(self, cmd: Any, src: tuple[int, int], dst: tuple[int, int]) -> None:
        vk = self.vk
        vk.vkCmdPipelineBarrier(cmd, src[0], dst[0], 0, 1, [vk.VkMemoryBarrier(
            srcAccessMask=src[1], dstAccessMask=dst[1])], 0, None, 0, None)

    def _to_general(self, cmd: Any, images: Any, stage: int, access: int) -> None:
        """Ready the images (whatever they held is dropped) to be written."""
        vk = self.vk
        vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stage, 0, 0, None, 0, None, len(images), [
            vk.VkImageMemoryBarrier(srcAccessMask=0, dstAccessMask=access,
                                    oldLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED, newLayout=vk.VK_IMAGE_LAYOUT_GENERAL,
                                    srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                                    dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                                    image=im.image, subresourceRange=self._range()) for im in images])

    def _gl_wait(self, semaphore: int, images: Any) -> None:
        n = len(images)
        self.gl["glWaitSemaphoreEXT"](semaphore, 0, None, n, (_uint * n)(*(im.texture for im in images)),
                                      (_uint * n)(*[GL_LAYOUT_GENERAL_EXT] * n))

    def _build(self, cmd: Any, geometry: Any, kind: int, count: int, accel: Any, scratch: int) -> None:
        vk, ffi = self.vk, self.vk.ffi
        info = vk.VkAccelerationStructureBuildGeometryInfoKHR(
            type=kind, flags=vk.VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            mode=vk.VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, dstAccelerationStructure=accel,
            pGeometries=[geometry], scratchData=vk.VkDeviceOrHostAddressKHR(deviceAddress=scratch))
        spans = ffi.new("VkAccelerationStructureBuildRangeInfoKHR[1]")
        spans[0].primitiveCount = count
        self.ext["vkCmdBuildAccelerationStructuresKHR"](
            cmd, 1, [info], ffi.new("VkAccelerationStructureBuildRangeInfoKHR*[1]", [spans]))

    def _sizes(self, geometry: Any, kind: int, count: int) -> Any:
        vk = self.vk
        info = vk.VkAccelerationStructureBuildGeometryInfoKHR(
            type=kind, flags=vk.VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            mode=vk.VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, pGeometries=[geometry])
        sizes = vk.VkAccelerationStructureBuildSizesInfoKHR()
        self.ext["vkGetAccelerationStructureBuildSizesKHR"](
            self.device, vk.VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, info, [count], sizes)
        return sizes

    def _accel(self, kind: int, sizes: Any) -> tuple[Any, _Buffer, _Buffer]:
        """(structure, its storage, scratch memory)"""
        vk = self.vk
        storage = self._buffer(sizes.accelerationStructureSize,
                               vk.VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, host=False)
        scratch = self._buffer(sizes.buildScratchSize + self.scratch_align, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host=False)
        accel = self.ext["vkCreateAccelerationStructureKHR"](self.device, vk.VkAccelerationStructureCreateInfoKHR(
            buffer=storage.handle, size=sizes.accelerationStructureSize, type=kind), None)
        return accel, storage, scratch

    def _aligned(self, address: int) -> int:
        return (address + self.scratch_align - 1) // self.scratch_align * self.scratch_align

    def _mesh(self, item: Instance) -> _Geometry:
        found = self.geometry.get(item.mesh)
        if found is not None:
            return found
        vk = self.vk
        vertices, indices = item.buffers()
        usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | \
            vk.VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
        vbo, ibo = self._buffer(len(vertices), usage, vertices), self._buffer(len(indices), usage, indices)
        triangles = vk.VkAccelerationStructureGeometryTrianglesDataKHR(
            vertexFormat=vk.VK_FORMAT_R32G32B32_SFLOAT, vertexStride=48, maxVertex=len(vertices) // 48 - 1,
            vertexData=vk.VkDeviceOrHostAddressConstKHR(deviceAddress=vbo.address), indexType=vk.VK_INDEX_TYPE_UINT32,
            indexData=vk.VkDeviceOrHostAddressConstKHR(deviceAddress=ibo.address))
        geometry = vk.VkAccelerationStructureGeometryKHR(
            geometryType=vk.VK_GEOMETRY_TYPE_TRIANGLES_KHR, flags=vk.VK_GEOMETRY_OPAQUE_BIT_KHR,
            geometry=vk.VkAccelerationStructureGeometryDataKHR(triangles=triangles))
        kind, count = vk.VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, len(indices) // 12
        accel, storage, scratch = self._accel(kind, self._sizes(geometry, kind, count))
        self._build(self._begin(), geometry, kind, count, accel, self._aligned(scratch.address))
        self._submit()
        self._free(scratch)
        address = self._address("vkGetAccelerationStructureDeviceAddressKHR",
                                vk.VkAccelerationStructureDeviceAddressInfoKHR(accelerationStructure=accel))
        found = self.geometry[item.mesh] = _Geometry(vbo, ibo, storage, accel, address)
        return found

    def forget(self, mesh: Any) -> None:
        """The mesh is gone: free its geometry (its key may be used again)."""
        found = self.geometry.pop(mesh, None)
        if found is not None:
            self.ext["vkDestroyAccelerationStructureKHR"](self.device, found.accel, None)
            for buffer in (found.vertices, found.indices, found.storage):
                self._free(buffer)

    def _scene_geometry(self) -> Any:
        vk = self.vk
        return vk.VkAccelerationStructureGeometryKHR(
            geometryType=vk.VK_GEOMETRY_TYPE_INSTANCES_KHR,
            geometry=vk.VkAccelerationStructureGeometryDataKHR(
                instances=vk.VkAccelerationStructureGeometryInstancesDataKHR(
                    data=vk.VkDeviceOrHostAddressConstKHR(deviceAddress=self.tlas_input.address))))

    # A frame -------------------------------------------------------------------------------------------------
    def _resize(self, size: tuple[int, int]) -> None:
        vk = self.vk
        self._free_images()
        self.size = size
        top = vk.VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
        if self._tlas is None:
            accel, storage, scratch = self._accel(top, self._sizes(self._scene_geometry(), top, MAX_INSTANCES))
            self._tlas = (accel, storage, scratch, self._aligned(scratch.address))
        for i in range(RING):
            light = self._image(size)
            self.images.append((light, light))  # so a failure below frees the first
            reflect = self._image(size)
            self.images[i] = (light, reflect)
            if self.semaphores_shared:
                self.semaphores.append(self._semaphore())
            writes = [
                vk.VkWriteDescriptorSet(
                    pNext=vk.VkWriteDescriptorSetAccelerationStructureKHR(pAccelerationStructures=[self._tlas[0]]),
                    dstSet=self.sets[i], dstBinding=0, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR),
                vk.VkWriteDescriptorSet(
                    dstSet=self.sets[i], dstBinding=1, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[vk.VkDescriptorBufferInfo(self.records.handle, 0, self.records.size)])]
            for binding, image in ((2, light), (3, reflect)):
                writes.append(vk.VkWriteDescriptorSet(
                    dstSet=self.sets[i], dstBinding=binding, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    pImageInfo=[vk.VkDescriptorImageInfo(None, image.view, vk.VK_IMAGE_LAYOUT_GENERAL)]))
            vk.vkUpdateDescriptorSets(self.device, len(writes), writes, 0, None)

    def trace(self, view: Any, size: tuple[int, int], items: list[Instance], sky: tuple, ground: tuple,
              shadows: bool = True) -> None:
        """Trace what ``view`` sees of ``items`` and bind the two images to :data:`UNITS`."""
        vk = self.vk
        if size != self.size:
            gltex.gl().glFinish()  # the old images may still be in use
            self._resize(size)
        vk.forget()
        items = items[:MAX_INSTANCES]
        meshes = [self._mesh(item) for item in items]  # new ones are built here
        records, tlas = bytearray(), bytearray()
        for i, (item, mesh) in enumerate(zip(items, meshes)):
            records += struct.pack("<2Q16f", mesh.vertices.address, mesh.indices.address,
                                   *item.tint, 1.0 if item.vertex_color else 0.0, *item.emissive, 0.0,
                                   *item.light_dir, 0.0, *item.light_color, 0.0)
            m = item.matrix
            tlas += struct.pack("<12f2IQ", m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14],
                                i | 0xFF << 24, vk.VK_GEOMETRY_INSTANCE_TRIANGLE_FRONT_COUNTERCLOCKWISE_BIT_KHR << 24,
                                mesh.address)
        self.records.mapped[:len(records)] = bytes(records)
        self.tlas_input.mapped[:len(tlas)] = bytes(tlas)
        half = np.tan(view.fov / 2)
        aspect = view.size[0] / max(1, view.size[1])
        camera = struct.pack("<24f", *view.eye, 1.0 if shadows else 0.0, *(c * half * aspect for c in view.right), 0.0,
                             *(c * half for c in view.up), 0.0, *view.forward, 0.0, *sky, 0.0, *ground, 0.0)
        if self.traced:  # everything drawn from the last images has been submitted by now
            self.fences[self.turn] = self.gl["glFenceSync"](GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
        self.turn = (self.turn + 1) % RING
        self._wait(self.turn)
        self.traced = True
        pair = self.images[self.turn]
        assert self._tlas is not None
        cmd = self._begin()
        self._build(cmd, self._scene_geometry(), vk.VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, len(items), self._tlas[0],
                    self._tlas[3])
        compute = vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        self._barrier(cmd, (vk.VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            vk.VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR),
                      (compute, vk.VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR))
        self._to_general(cmd, pair, compute, vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
        vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.layout, 0, 1, [self.sets[self.turn]], 0, None)
        vk.vkCmdPushConstants(cmd, self.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(camera),
                              vk.ffi.from_buffer(camera))
        vk.vkCmdDispatch(cmd, (size[0] + 7) // 8, (size[1] + 7) // 8, 1)
        everything = vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
        if self.share:
            self._barrier(cmd, (compute, vk.VK_ACCESS_SHADER_WRITE_BIT), (everything, vk.VK_ACCESS_MEMORY_READ_BIT))
        else:
            transfer = vk.VK_PIPELINE_STAGE_TRANSFER_BIT
            self._barrier(cmd, (compute, vk.VK_ACCESS_SHADER_WRITE_BIT), (transfer, vk.VK_ACCESS_TRANSFER_READ_BIT))
            for image in pair:
                vk.vkCmdCopyImageToBuffer(cmd, image.image, vk.VK_IMAGE_LAYOUT_GENERAL, image.copy.handle, 1, [
                    vk.VkBufferImageCopy(imageSubresource=vk.VkImageSubresourceLayers(vk.VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1),
                                         imageExtent=vk.VkExtent3D(size[0], size[1], 1))])
            self._barrier(cmd, (transfer, vk.VK_ACCESS_TRANSFER_WRITE_BIT),
                          (vk.VK_PIPELINE_STAGE_HOST_BIT, vk.VK_ACCESS_HOST_READ_BIT))
        self._submit(self.semaphores[self.turn][0] if self.semaphores_shared else None)
        if self.semaphores_shared:
            self._gl_wait(self.semaphores[self.turn][1], pair)
        if not self.share:
            for image in pair:
                self._upload(image)
        self.bind()

    def _wait(self, turn: int) -> None:
        fence = self.fences.pop(turn, None)
        if fence:
            self.gl["glClientWaitSync"](fence, GL_SYNC_FLUSH_COMMANDS_BIT, TIMEOUT_NS)
            self.gl["glDeleteSync"](fence)

    def bind(self) -> None:
        g = gltex.gl()
        for unit, image in zip(UNITS, self.images[self.turn]):
            g.glActiveTexture(gltex.GL_TEXTURE0 + unit)
            g.glBindTexture(GL_TEXTURE_2D, image.texture)

    # Letting go ----------------------------------------------------------------------------------------------
    def _free_images(self) -> None:
        for turn in list(self.fences):
            self._wait(turn)
        self.traced = False
        for a, b in self.images:
            self._free_image(a)
            if b is not a:
                self._free_image(b)
        for semaphore, name in self.semaphores:
            self.gl["glDeleteSemaphoresEXT"](1, ctypes.byref(_uint(name)))
            self.vk.vkDestroySemaphore(self.device, semaphore, None)
        self.images, self.semaphores = [], []

    def release(self) -> None:
        vk = self.vk
        if self.device is not None:
            try:
                vk.vkDeviceWaitIdle(self.device)
            except vk.VkError:
                pass  # the device was lost: everything below still frees its own side
            self._free_images()
            for mesh in list(self.geometry):
                self.forget(mesh)
            if self._tlas is not None:
                self.ext["vkDestroyAccelerationStructureKHR"](self.device, self._tlas[0], None)
                self._tlas = None
            for buffer in list(self._buffers):
                self._free(buffer)
            for name, destroy in (("descriptor_pool", vk.vkDestroyDescriptorPool), ("pipeline", vk.vkDestroyPipeline),
                                  ("layout", vk.vkDestroyPipelineLayout),
                                  ("set_layout", vk.vkDestroyDescriptorSetLayout), ("fence", vk.vkDestroyFence),
                                  ("pool", vk.vkDestroyCommandPool)):
                if getattr(self, name, None) is not None:
                    destroy(self.device, getattr(self, name), None)
            vk.vkDestroyDevice(self.device, None)
            self.device = None
        if self.instance is not None:
            vk.vkDestroyInstance(self.instance, None)
            self.instance = None


def create(extensions: set[str], share: bool = True) -> RayTracer | None:
    """A ray tracer for the current OpenGL context: sharing memory with it if that works (and ``share``), else
    copying. ``None``, with the reason in :data:`unavailable`, where neither can."""
    global unavailable
    for sharing in (True, False) if share else (False,):
        try:
            if not gltex.available():
                raise Unavailable("OpenGL's functions can't be reached")
            tracer = RayTracer(extensions, sharing)
            log.info("Ray tracing on: %s, %s", tracer.name, "sharing memory with OpenGL" if sharing else "copying to OpenGL")
            unavailable = ""
            return tracer
        except Unavailable as error:
            unavailable = str(error)
            log.info("Ray tracing (%s): %s", "sharing" if sharing else "copying", unavailable,
                     exc_info=error if error.__cause__ is not None else None)
        except Exception as error:  # noqa: BLE001 - ray tracing is an extra: never stop the game for it
            log.exception("Ray tracing could not start")
            unavailable = f"it could not start ({type(error).__name__})"
    log.info("Ray tracing unavailable: %s", unavailable)
    return None
