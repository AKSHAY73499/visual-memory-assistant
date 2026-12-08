/**
 * main.js
 * Handles responsive sidebar toggling and loading spinners on form submission.
 */

document.addEventListener("DOMContentLoaded", () => {
  const sidebar = document.getElementById("appSidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const toggleBtn = document.getElementById("sidebarToggle");

  if (toggleBtn && sidebar && backdrop) {
    const closeSidebar = () => {
      sidebar.classList.remove("open");
      backdrop.classList.remove("show");
    };

    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("show");
    });

    backdrop.addEventListener("click", closeSidebar);
  }

  // Toggle between annotated and original image on Memory Details page
  const viewModeRadios = document.querySelectorAll('input[name="imageViewMode"]');
  const detailImage = document.getElementById("detailMemoryImage");
  if (viewModeRadios.length && detailImage) {
    viewModeRadios.forEach((radio) => {
      radio.addEventListener("change", (event) => {
        const target = event.target;
        if (target.value === "annotated" && detailImage.dataset.annotated) {
          detailImage.src = detailImage.dataset.annotated;
        } else if (detailImage.dataset.original) {
          detailImage.src = detailImage.dataset.original;
        }
      });
    });
  }
});
