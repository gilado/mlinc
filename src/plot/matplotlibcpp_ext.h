#pragma once
#include "matplotlibcpp.h"

namespace matplotlibcpp {

/* Sets the window title of the current figure. */
inline void set_window_title(const std::string& title)
{
    detail::_interpreter::get();

    PyObject* pyplot = PyImport_ImportModule("matplotlib.pyplot");
    PyObject* fig = pyplot ? PyObject_CallMethod(pyplot,"gcf",NULL) : NULL;
    PyObject* canvas = fig ? PyObject_GetAttrString(fig,"canvas") : NULL;
    PyObject* manager = canvas ? PyObject_GetAttrString(canvas,"manager") : NULL;
    PyObject* res = manager ? PyObject_CallMethod(manager,"set_window_title",
                                                 "s",title.c_str()) : NULL;
    Py_XDECREF(manager);
    Py_XDECREF(canvas);
    Py_XDECREF(fig);
    Py_XDECREF(pyplot);
    if (!res) {
        PyErr_Print();
        throw std::runtime_error("Failed to set figure window title.");
    }
    Py_DECREF(res);
}

} // namespace matplotlibcpp
