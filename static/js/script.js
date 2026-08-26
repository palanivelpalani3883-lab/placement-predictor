document.addEventListener('DOMContentLoaded', function () {
  const sliders = document.querySelectorAll('input[type="range"]');

  sliders.forEach((slider) => {
    const valueBox = slider.parentElement.querySelector('.slider-value span');

    const updateValue = () => {
      if (valueBox) {
        valueBox.textContent = slider.value;
      }
    };

    updateValue();
    slider.addEventListener('input', updateValue);
  });
});
