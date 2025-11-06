import cv2
import numpy as np


def _color_quantization(img: np.ndarray, k: int = 8) -> np.ndarray:
    """Simple k-means color quantization. Returns an image with the same shape."""
    data = np.float32(img).reshape((-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    result = centers[labels.flatten()].reshape(img.shape)
    return result


def _soft_pastel_tint(img: np.ndarray, strength: float = 0.25) -> np.ndarray:
    """Apply a subtle pastel tint by shifting hue and slightly lowering saturation."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    # shift hue mildly toward pink/peach
    h = (h + 6) % 180
    # lower saturation a bit for soft pastel
    s = np.clip(s * (1.0 - 0.4 * strength), 0, 255)
    hsv_tinted = cv2.merge([h, s, v]).astype(np.uint8)
    return cv2.cvtColor(hsv_tinted, cv2.COLOR_HSV2BGR)


def cartoonify_image(img_bgr: np.ndarray, mode: str = 'soft') -> np.ndarray:
    """Produce a pastel, soft cartoonified BGR image.

    mode: 'soft' (default) or 'sketch' (adds clearer outlines)
    """
    if img_bgr is None:
        raise ValueError('input image is None')

    img = img_bgr.copy()
    h, w = img.shape[:2]
    import cv2
    import numpy as np


    def _color_quantization(img: np.ndarray, k: int = 8) -> np.ndarray:
        """Simple k-means color quantization. Returns an image with the same shape."""
        data = np.float32(img).reshape((-1, 3))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
        _, labels, centers = cv2.kmeans(data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        centers = np.uint8(centers)
        result = centers[labels.flatten()].reshape(img.shape)
        return result


    def _soft_pastel_tint(img: np.ndarray, strength: float = 0.25) -> np.ndarray:
        """Apply a subtle pastel tint by shifting hue and slightly lowering saturation."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        # shift hue mildly toward pink/peach
        h = (h + 6) % 180
        # lower saturation a bit for soft pastel
        s = np.clip(s * (1.0 - 0.4 * strength), 0, 255)
        hsv_tinted = cv2.merge([h, s, v]).astype(np.uint8)
        return cv2.cvtColor(hsv_tinted, cv2.COLOR_HSV2BGR)


    def cartoonify_image(img_bgr: np.ndarray, mode: str = 'soft') -> np.ndarray:
        """Produce a pastel, soft cartoonified BGR image.

        mode: 'soft' (default) or 'sketch' (adds clearer outlines)
        """
        if img_bgr is None:
            raise ValueError('input image is None')

        img = img_bgr.copy()
        import cv2
        import numpy as np


        def _color_quantization(img, k=10):
            data = np.float32(img).reshape((-1, 3))
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
            _, labels, centers = cv2.kmeans(data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
            centers = np.uint8(centers)
            res = centers[labels.flatten()]
            return res.reshape(img.shape)


        def _soft_pastel_tint(img, strength=0.35):
            # Soft pastel by small hue shift and reduced saturation
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            h, s, v = cv2.split(hsv)
            h = (h + 6) % 180
            s = np.clip(s * (1.0 - 0.30 * strength), 0, 255)
            hsv_tinted = cv2.merge([h, s, v]).astype(np.uint8)
            return cv2.cvtColor(hsv_tinted, cv2.COLOR_HSV2BGR)


        def _auto_canny(gray, sigma=0.33):
            med = np.median(gray)
            lower = int(max(0, (1.0 - sigma) * med))
            upper = int(min(255, (1.0 + sigma) * med))
            return cv2.Canny(gray, lower, upper)


        def cartoonify_image(img_bgr: np.ndarray) -> np.ndarray:
            """Pastel cartoonify with clearer, clean outlines and preserved details."""
            img = img_bgr.copy()
            h, w = img.shape[:2]
            # Resize down for speed but keep reasonable detail
            max_dim = 1200
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            # 1) Luminance clarity with CLAHE (on L channel)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            L, A, B = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            Lc = clahe.apply(L)
            img_clahe = cv2.cvtColor(cv2.merge([Lc, A, B]), cv2.COLOR_LAB2BGR)

            # 2) Gentle edge-preserving smoothing
            smooth = img_clahe.copy()
            for _ in range(2):
                smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=60, sigmaSpace=60)

            # 3) Posterize
            quant = _color_quantization(smooth, k=10)

            # 4) Pastel tint (subtle)
            pastel = _soft_pastel_tint(quant, strength=0.45)

            # 5) Edges: combine adaptive (sketch) and auto-Canny for clean thin lines
            gray = cv2.cvtColor(img_clahe, cv2.COLOR_BGR2GRAY)
            gray_blur = cv2.medianBlur(gray, 5)
            adapt = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                          cv2.THRESH_BINARY_INV, 9, 7)
            adapt = cv2.GaussianBlur(adapt, (3, 3), 0)
            canny = _auto_canny(gray, sigma=0.33)
            # thin the Canny a touch
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            canny = cv2.morphologyEx(canny, cv2.MORPH_ERODE, kernel, iterations=1)
            # combine
            edges = cv2.bitwise_or(adapt, canny)

            # 6) Base blend and soft edge coloration
            base = cv2.detailEnhance(pastel, sigma_s=8, sigma_r=0.15)
            combined = cv2.addWeighted(base, 0.92, quant, 0.08, 0)

            # Create a dark outline overlay to make lines clean but not harsh
            edge_mask = (edges.astype(np.float32) / 255.0)[..., None]
            outline_color = np.array([25, 25, 25], dtype=np.float32)  # soft dark gray
            outline = np.tile(outline_color, (combined.shape[0], combined.shape[1], 1))
            result = combined.astype(np.float32) * (1 - 0.18 * edge_mask) + outline * (0.18 * edge_mask)
            result = np.clip(result, 0, 255).astype(np.uint8)

            # 7) Gentle unsharp mask to increase clarity without noise
            sharpen = cv2.addWeighted(result, 1.12, cv2.GaussianBlur(result, (0, 0), 1.0), -0.12, 0)

            # 8) Minimal vignette (very subtle)
            rows, cols = sharpen.shape[:2]
            kernel_x = cv2.getGaussianKernel(cols, cols / 2.0)
            kernel_y = cv2.getGaussianKernel(rows, rows / 2.0)
            kernel2d = kernel_y * kernel_x.T
            mask_v = kernel2d / kernel2d.max()
            mask_v = 0.99 + 0.01 * mask_v  # very subtle
            vignette = (sharpen.astype(np.float32) * mask_v[..., None]).astype(np.uint8)

            return vignette
            import sys
            if len(sys.argv) > 1:
                img = cv2.imread(sys.argv[1])
                out = cartoonify_image(img)
                cv2.imwrite('out_cartoon.png', out)

    center = np.uint8(center)
    res = center[label.flatten()]
    result = res.reshape((img.shape))
    return result


def _soft_pastel_tint(img, strength=0.25):
    # Apply a soft pastel tint by shifting hues and lowering saturation slightly
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    import cv2
    import numpy as np


    def _color_quantization(img: np.ndarray, k: int = 10) -> np.ndarray:
        """K-means color quantization to reduce colors while keeping structure."""
        data = np.float32(img).reshape((-1, 3))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
        _, labels, centers = cv2.kmeans(data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        centers = np.uint8(centers)
        return centers[labels.flatten()].reshape(img.shape)


    def _soft_pastel_tint(img: np.ndarray, strength: float = 0.35) -> np.ndarray:
        """Subtle pastel tint by small hue shift and reduced saturation."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        h = (h + 6) % 180
        s = np.clip(s * (1.0 - 0.30 * strength), 0, 255)
        hsv_tinted = cv2.merge([h, s, v]).astype(np.uint8)
        return cv2.cvtColor(hsv_tinted, cv2.COLOR_HSV2BGR)


    def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
        med = float(np.median(gray))
        lower = int(max(0, (1.0 - sigma) * med))
        upper = int(min(255, (1.0 + sigma) * med))
        return cv2.Canny(gray, lower, upper)


    def cartoonify_image(img_bgr: np.ndarray) -> np.ndarray:
        """Pastel cartoonify with clear, clean outlines and preserved detail."""
        if img_bgr is None:
            raise ValueError("input image is None")

        img = img_bgr.copy()
        h, w = img.shape[:2]
        max_dim = 1200
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # 1) Luminance clarity (CLAHE on L channel)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        Lc = clahe.apply(L)
        img_clahe = cv2.cvtColor(cv2.merge([Lc, A, B]), cv2.COLOR_LAB2BGR)

        # 2) Gentle edge-preserving smoothing
        smooth = img_clahe.copy()
        for _ in range(2):
            smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=60, sigmaSpace=60)

        # 3) Posterize
        quant = _color_quantization(smooth, k=10)

        # 4) Pastel tint (subtle)
        pastel = _soft_pastel_tint(quant, strength=0.45)

        # 5) Edges: adaptive + auto Canny
        gray = cv2.cvtColor(img_clahe, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 5)
        adapt = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY_INV, 9, 7)
        adapt = cv2.GaussianBlur(adapt, (3, 3), 0)
        canny = _auto_canny(gray, sigma=0.33)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        canny = cv2.morphologyEx(canny, cv2.MORPH_ERODE, kernel, iterations=1)
        edges = cv2.bitwise_or(adapt, canny)

        # 6) Base blend
        base = cv2.detailEnhance(pastel, sigma_s=8, sigma_r=0.15)
        combined = cv2.addWeighted(base, 0.92, quant, 0.08, 0)

        # 7) Clean dark outlines (subtle darkening along edges)
        edge_mask = (edges.astype(np.float32) / 255.0)[..., None]
        outline_color = np.array([25, 25, 25], dtype=np.float32)
        outline = np.tile(outline_color, (combined.shape[0], combined.shape[1], 1))
        result = combined.astype(np.float32) * (1 - 0.18 * edge_mask) + outline * (0.18 * edge_mask)
        result = np.clip(result, 0, 255).astype(np.uint8)

        # 8) Gentle unsharp mask for clarity
        result = cv2.addWeighted(result, 1.12, cv2.GaussianBlur(result, (0, 0), 1.0), -0.12, 0)

        # 9) Very subtle vignette
        rows, cols = result.shape[:2]
        kernel_x = cv2.getGaussianKernel(cols, cols / 2.0)
        kernel_y = cv2.getGaussianKernel(rows, rows / 2.0)
        kernel2d = kernel_y * kernel_x.T
        mask_v = kernel2d / kernel2d.max()
        mask_v = 0.99 + 0.01 * mask_v
        result = (result.astype(np.float32) * mask_v[..., None]).astype(np.uint8)

        return result


    if __name__ == "__main__":
        import sys
        if len(sys.argv) > 1:
            src = cv2.imread(sys.argv[1])
            out = cartoonify_image(src)
            cv2.imwrite("out_cartoon.png", out)
        final = cv2.detailEnhance(final, sigma_s=8, sigma_r=0.15)
        return final

    return result


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
        out = cartoonify_image(img)
        cv2.imwrite('out_cartoon.png', out)

