function BrandLogo({ darkMode = false, size = "md", className = "" }) {
  const sizeClass =
    size === "lg"
      ? "text-5xl"
      : size === "sm"
        ? "text-2xl"
        : "text-3xl";

  return (
    <span
      className={`inline-block font-extrabold tracking-tight leading-none select-none ${sizeClass} ${
        darkMode ? "text-[#7FD3BE]" : "text-[#2D6658]"
      } ${className}`}
    >
      MindBridge
    </span>
  );
}

export default BrandLogo;
