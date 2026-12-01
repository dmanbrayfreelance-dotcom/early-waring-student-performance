import React, { useEffect, useRef } from "react";
import ApexCharts from "apexcharts";

export default function ApexChart({ options, series, type = "bar", height = 240, className = "" }) {
  const containerRef = useRef(null);
  const chartRef = useRef(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const config = {
      ...options,
      chart: {
        ...(options?.chart || {}),
        type,
        height,
        fontFamily: "Plus Jakarta Sans, sans-serif",
      },
      series,
    };

    if (chartRef.current) {
      chartRef.current.destroy();
    }

    chartRef.current = new ApexCharts(containerRef.current, config);
    chartRef.current.render();

    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
        chartRef.current = null;
      }
    };
  }, [options, series, type, height]);

  return <div ref={containerRef} className={className} />;
}
